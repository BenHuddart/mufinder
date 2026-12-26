"""Map a relaxed muon supercell onto its pristine host for finite-cell corrections.

A muon relaxation displaces the host ions around the muon. Local properties such
as nuclear second moments and dipolar fields are corrected for those
displacements with a finite-cell difference: the property of the displaced
ions in the relaxed supercell minus the property of the same ions at their
pristine sites, added to the converged pristine lattice sum. This module builds
the pairing those corrections need. It validates that the relaxed structure is
a supercell of the host, that the correction cell is finite, that the selected
muon site is the relaxed muon, and that every displaced ion maps onto exactly
one pristine site. It also carries a pairing to a symmetry-equivalent muon site.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.ase_bridge import is_muon_label, structure_to_ase_atoms
from mufinder.science.lattice import (
    MUON_FRACTIONAL_SNAP_TOLERANCE,
    nearest_image_delta,
    nearest_image_delta_matrix,
    nearest_image_deltas,
    nearest_image_distance_matrix,
    wrap_fractional,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    operation_images,
    spglib_cell,
    symmetry_operations,
)
from mufinder.science.supercell_matching import detect_supercell_matrix_from_lattices

SupercellMatrix = tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]

DEFAULT_MUON_TOLERANCE_ANG = 0.5
"""Largest distance between the selected site and the relaxed muon, after lattice translations."""

_SYMMETRY_ATOM_TOLERANCE_ANG = 0.05
_TRIAL_RMS_TIE_TOLERANCE_ANG = 1e-3


class MuonDistortionError(ValueError):
    """Raised when a relaxed muon structure cannot be paired with its pristine host."""


@dataclass(frozen=True, slots=True)
class HostFrameMuonGeometry:
    """Single-pass host-frame geometry diagnostics for a relaxed muon supercell."""

    supercell_matrix: SupercellMatrix
    host_centroid_shift_fractional: tuple[float, float, float]
    host_centroid_shift_ang: float
    host_frame_muon_fractional: tuple[float, float, float]
    host_displacements_ang: np.ndarray
    max_host_displacement_ang: float


@dataclass(frozen=True, slots=True)
class MuonDistortion:
    """Displaced host ions around one muon site, paired with their pristine sites.

    Every array has one row per host ion of the relaxed supercell. Vectors run
    from the muon to the ion in Angstrom, in the pristine host frame: the
    pristine vectors start at the selected site, the distorted vectors at the
    relaxed muon, so a rigid drift of the relaxed cell cancels. ``atom_indices``
    and ``cell_offsets`` name each ion's pristine site as an atom of the
    pristine structure, indexed in its full species list (any muon marker
    included), plus an integer lattice translation of the host cell.
    """

    supercell_matrix: SupercellMatrix
    supercell_lattice: np.ndarray
    muon_fractional: tuple[float, float, float]
    muon_offset_ang: float
    symbols: tuple[str, ...]
    atom_indices: np.ndarray
    cell_offsets: np.ndarray
    pristine_vectors: np.ndarray
    distorted_vectors: np.ndarray
    n_atoms_unwrapped: int
    raw_muon_fractional: tuple[float, float, float] | None = None
    host_frame_muon_fractional: tuple[float, float, float] | None = None
    host_centroid_shift_fractional: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def displacements(self) -> np.ndarray:
        """Return each ion's displacement relative to the muon, in Angstrom."""

        return self.distorted_vectors - self.pristine_vectors


@dataclass(frozen=True, slots=True)
class _HostPairingContext:
    supercell_matrix: SupercellMatrix
    matrix: np.ndarray
    unit_lattice: np.ndarray
    supercell_lattice: np.ndarray
    unit_symbols: list[str]
    unit_frac: np.ndarray
    unit_rows: np.ndarray
    host_symbols: list[str]
    host_frac_super: np.ndarray


def _prepare_host_pairing_context(
    pristine_structure: Structure,
    distorted_structure: Structure,
    *,
    error: type[Exception],
) -> _HostPairingContext:
    unit_symbols, unit_frac, unit_rows = _host_sites(pristine_structure, error=error)
    if not unit_symbols:
        raise error("Pristine structure does not contain any host atoms.")
    host_symbols, host_frac_super, _host_rows = _host_sites(distorted_structure, error=error)
    if not host_symbols:
        raise error("Distorted structure does not contain any host atoms.")

    detection = detect_supercell_matrix_from_lattices(
        pristine_structure.lattice_vectors,
        distorted_structure.lattice_vectors,
    )
    # A detected supercell has a positive determinant, so the correction cell is finite.
    if not detection.is_supercell:
        raise error("Could not identify a matching pristine supercell for the distorted structure.")
    matrix = np.asarray(detection.matrix, dtype=float)
    unit_lattice = np.asarray(pristine_structure.lattice_vectors, dtype=float)
    supercell_lattice = matrix @ unit_lattice

    _check_composition(unit_symbols, host_symbols, detection.determinant, error=error)
    return _HostPairingContext(
        supercell_matrix=detection.matrix,
        matrix=matrix,
        unit_lattice=unit_lattice,
        supercell_lattice=supercell_lattice,
        unit_symbols=unit_symbols,
        unit_frac=unit_frac,
        unit_rows=unit_rows,
        host_symbols=host_symbols,
        host_frac_super=host_frac_super,
    )


def _single_muon_supercell_position(
    distorted_structure: Structure,
    *,
    error: type[Exception],
) -> tuple[int, np.ndarray]:
    labels = [str(label) for label in distorted_structure.species]
    muon_indices = [index for index, label in enumerate(labels) if is_muon_label(label)]
    if not muon_indices:
        raise error("Distorted structure does not contain a muon marker.")
    if len(muon_indices) > 1:
        raise error("Distorted structure contains more than one muon marker.")
    muon_index = muon_indices[0]
    frac_super = np.asarray(distorted_structure.fractional_positions, dtype=float).reshape(-1, 3)
    return muon_index, frac_super[muon_index]


def _pair_host_only(
    context: _HostPairingContext,
    *,
    error: type[Exception],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair distorted host ions to pristine sites and return ``(shift, indices, offsets)``.

    ``shift`` is the unweighted host-ion centroid displacement in pristine host
    fractional coordinates, folded to its shortest periodic image relative to
    the origin. Pairing searches ``{-1, 0, +1}^3`` lattice shifts in Cartesian
    distance and evaluates candidate sublattice origin alignments so rigid host
    drifts of any magnitude are removed before evaluating the muon position.
    """

    host_unit = context.host_frac_super @ context.matrix
    unit_frac = context.unit_frac
    unit_symbols = context.unit_symbols
    host_symbols = context.host_symbols
    unit_lattice = context.unit_lattice
    matrix = context.matrix

    trial_shifts: list[np.ndarray] = [np.zeros(3, dtype=float)]
    counts: dict[str, int] = {}
    for symbol in unit_symbols:
        counts[symbol] = counts.get(symbol, 0) + 1
    rare_symbol = min(counts, key=lambda sym: counts[sym])
    ref_host_row = next(index for index, symbol in enumerate(host_symbols) if symbol == rare_symbol)
    for unit_index, symbol in enumerate(unit_symbols):
        if symbol != rare_symbol:
            continue
        candidate = np.asarray(
            nearest_image_delta(host_unit[ref_host_row], unit_frac[unit_index], unit_lattice),
            dtype=float,
        )
        if not any(np.allclose(candidate, existing, atol=1e-9) for existing in trial_shifts):
            trial_shifts.append(candidate)

    zero = np.zeros(3, dtype=float)
    valid_trials: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    fallback_pair: tuple[np.ndarray, np.ndarray] | None = None

    for tau in trial_shifts:
        shift = tau.copy()
        idx, off = _nearest_pristine_sites(
            host_unit - shift, host_symbols, unit_frac, unit_symbols, unit_lattice
        )
        if fallback_pair is None:
            fallback_pair = (idx, off)
        for _ in range(2):
            residual = (host_unit - shift) - (unit_frac[idx] + off)
            shift = np.asarray(
                nearest_image_delta(shift + np.mean(residual, axis=0), zero, unit_lattice),
                dtype=float,
            )
            idx, off = _nearest_pristine_sites(
                host_unit - shift, host_symbols, unit_frac, unit_symbols, unit_lattice
            )
        if not _is_one_to_one(idx, off, matrix):
            continue
        cart_residuals = ((host_unit - shift) - (unit_frac[idx] + off)) @ unit_lattice
        rms_ang = float(np.sqrt(np.mean(np.sum(cart_residuals**2, axis=1))))
        shift_norm_ang = float(np.linalg.norm(shift @ unit_lattice))
        valid_trials.append((rms_ang, shift_norm_ang, shift, idx, off))

    if not valid_trials:
        assert fallback_pair is not None
        _check_one_to_one(fallback_pair[0], fallback_pair[1], matrix, error=error)
        raise error("The distorted-to-pristine atom mapping is not one-to-one.")  # pragma: no cover

    min_rms = min(item[0] for item in valid_trials)
    tied = [item for item in valid_trials if item[0] <= min_rms + _TRIAL_RMS_TIE_TOLERANCE_ANG]
    best = min(tied, key=lambda item: (item[1], item[0]))
    return best[2], best[3], best[4]


def _host_has_bulk_drift(
    centered_disps_unit: np.ndarray,
    host_shift_unit: np.ndarray,
    unit_lattice: np.ndarray,
) -> bool:
    """Return whether subtracting ``host_shift_unit`` reduces the median host displacement."""

    raw_norms_ang = np.linalg.norm((centered_disps_unit + host_shift_unit) @ unit_lattice, axis=1)
    centered_norms_ang = np.linalg.norm(centered_disps_unit @ unit_lattice, axis=1)
    return float(np.median(raw_norms_ang)) > float(np.median(centered_norms_ang)) + 1e-12


def rigid_host_drift_supercell_fractional(
    reference_structure: Structure,
    target_structure: Structure,
    *,
    error: type[Exception] = MuonDistortionError,
) -> tuple[float, float, float]:
    """Return rigid host-lattice drift in ``target_structure``'s fractional coordinates.

    Pairs host ions of ``target_structure`` against ``reference_structure`` and
    returns the host centroid shift converted into ``target_structure``'s
    supercell fractional coordinates when removing it strictly reduces the
    median per-atom host displacement magnitude; returns ``(0.0, 0.0, 0.0)``
    when the host sublattice exhibits no bulk drift.

    This gated centroid is the drift of the muon distortion readouts. Energy
    Barriers uses :func:`rigid_host_drift_median_supercell_fractional`, which
    follows a rigid translation exactly whatever the local relaxation.
    """

    context = _prepare_host_pairing_context(reference_structure, target_structure, error=error)
    host_shift, raw_idx, raw_off = _pair_host_only(context, error=error)
    host_unit = context.host_frac_super @ context.matrix
    centered_disps = (host_unit - host_shift) - (context.unit_frac[raw_idx] + raw_off)
    if not _host_has_bulk_drift(centered_disps, host_shift, context.unit_lattice):
        return (0.0, 0.0, 0.0)
    drift_super = host_shift @ np.linalg.inv(context.matrix)
    return (float(drift_super[0]), float(drift_super[1]), float(drift_super[2]))


def rigid_host_drift_median_supercell_fractional(
    reference_structure: Structure,
    target_structure: Structure,
    *,
    error: type[Exception] = MuonDistortionError,
    unpaired_drift: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """Return the median rigid host drift in ``target_structure``'s fractional coordinates.

    Pairs host ions of ``target_structure`` against ``reference_structure`` and
    returns the geometric median (:func:`geometric_median`) of the paired
    displacements (target minus reference, nearest image) in Cartesian
    coordinates, given in ``target_structure``'s supercell fractional
    coordinates. A rigid translation of the whole cell changes it by exactly that
    translation, rotating the cell rotates it, and the few ions a muon pushes do
    not move it. Energy Barriers takes this drift out of each relaxed cell before
    applying the pristine host's symmetry operations; the muon distortion readouts
    use the gated centroid of :func:`rigid_host_drift_supercell_fractional`.

    When the host ions cannot be paired, ``unpaired_drift`` is returned if given and
    ``error`` is raised otherwise; a median that cannot be found always raises ``error``.
    """

    try:
        context = _prepare_host_pairing_context(reference_structure, target_structure, error=error)
        _shift, idx, off = _pair_host_only(context, error=error)
    except error:
        if unpaired_drift is None:
            raise
        values = [float(value) for value in unpaired_drift]
        return (values[0], values[1], values[2])
    host_unit = context.host_frac_super @ context.matrix
    # Each displacement is measured to the ion's own paired site, so the pairing's
    # trial shift only chooses the pairs, never the value.
    displacements_cart = (host_unit - (context.unit_frac[idx] + off)) @ context.unit_lattice
    drift_super = geometric_median(displacements_cart, error=error) @ np.linalg.inv(
        context.supercell_lattice
    )
    return (float(drift_super[0]), float(drift_super[1]), float(drift_super[2]))


_GEOMETRIC_MEDIAN_TOLERANCE_ANG = 1e-10
_GEOMETRIC_MEDIAN_MAX_ITERATIONS = 1000


def geometric_median(
    points: np.ndarray, *, error: type[Exception] = MuonDistortionError
) -> np.ndarray:
    """Return the geometric median of ``points`` (rows, Cartesian Å).

    The point that minimises the summed distance to every row, found from the mean
    by Newton steps on that sum, each kept only if it lowers the sum and otherwise
    replaced by a Weiszfeld step (Vardi and Zhang's at a row the estimate sits on),
    until a step is shorter than 1e-10 Å. Newton's steps cross the nearly flat
    valley between two equal clusters of rows that Weiszfeld's crawl along. The
    result moves with a translation of every row, turns with a rotation, and stays
    put however far fewer than half the rows move. Each step first asks whether
    the row nearest the estimate is the only median (the unit pulls of the other
    rows sum to less than the rows there); if so it returns their mean, so a rigid
    shift, or a majority of rows at one place, comes back exactly. Raises
    ``error`` for no rows or if the iteration does not converge.
    """

    rows = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(rows) == 0:
        raise error("There are no host ion displacements to take a median of.")

    def total_distance(point: np.ndarray) -> float:
        return float(np.linalg.norm(rows - point, axis=1).sum())

    estimate = rows.mean(axis=0)
    for _ in range(_GEOMETRIC_MEDIAN_MAX_ITERATIONS):
        nearest = rows[int(np.argmin(np.linalg.norm(rows - estimate, axis=1)))]
        to_nearest = np.linalg.norm(rows - nearest, axis=1)
        at_nearest = to_nearest <= _GEOMETRIC_MEDIAN_TOLERANCE_ANG
        others = ~at_nearest
        pull = ((rows[others] - nearest) / to_nearest[others, None]).sum(axis=0)
        if float(np.linalg.norm(pull)) < int(np.count_nonzero(at_nearest)) - 1e-12:
            return rows[at_nearest].mean(axis=0)

        offsets = estimate - rows
        distances = np.linalg.norm(offsets, axis=1)
        coincident = distances <= _GEOMETRIC_MEDIAN_TOLERANCE_ANG
        away = rows[~coincident]
        weights = 1.0 / distances[~coincident]
        weighted_mean = (weights[:, None] * away).sum(axis=0) / weights.sum()
        n_coincident = int(np.count_nonzero(coincident))
        if n_coincident:
            # Vardi-Zhang: a row the estimate sits on pulls with the weight of its count.
            pull_here = float(np.linalg.norm((weights[:, None] * (away - estimate)).sum(axis=0)))
            share = min(1.0, n_coincident / pull_here)
            step_to = (1.0 - share) * weighted_mean + share * estimate
        else:
            units = offsets * weights[:, None]
            gradient = units.sum(axis=0)
            hessian = weights.sum() * np.eye(3) - (
                weights[:, None, None] * (units[:, :, None] * units[:, None, :])
            ).sum(axis=0)
            newton = estimate - np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            step_to = (
                newton
                if np.all(np.isfinite(newton)) and total_distance(newton) < total_distance(estimate)
                else weighted_mean
            )
        step = float(np.linalg.norm(step_to - estimate))
        estimate = step_to
        if step <= _GEOMETRIC_MEDIAN_TOLERANCE_ANG:
            return estimate
    raise error(
        "The host drift (the geometric median of the host ions' displacements) did not "
        f"converge in {_GEOMETRIC_MEDIAN_MAX_ITERATIONS} steps."
    )


def supercell_host_centroid_shift_fractional(
    seed_structure: Structure,
    relaxed_structure: Structure,
) -> tuple[float, float, float] | None:
    """Return unweighted host-ion centroid shift directly in supercell fractional coordinates.

    Matches non-muon ions 1-to-1 by CASTEP ``(species, k)`` index between
    ``seed_structure`` and ``relaxed_structure`` on the same supercell lattice.
    Anchors on host ion 0's shortest supercell periodic displacement ``tau0``
    and averages ``tau0 + nearest_image_delta(final[i] - tau0, seed[i], L_super)``
    over all host ions, avoiding primitive-host periodic aliasing when rigid
    supercell drift exceeds half a primitive host lattice vector. Returns
    ``None`` if lattices or per-species host counts do not match.
    """

    seed_lat = np.asarray(seed_structure.lattice_vectors, dtype=float)
    relaxed_lat = np.asarray(relaxed_structure.lattice_vectors, dtype=float)
    if seed_lat.shape != (3, 3) or relaxed_lat.shape != (3, 3):
        return None
    if not np.allclose(seed_lat, relaxed_lat, atol=1e-2):
        return None
    if len(seed_structure.species) != len(seed_structure.fractional_positions):
        return None
    if len(relaxed_structure.species) != len(relaxed_structure.fractional_positions):
        return None

    seed_by_species: dict[str, list[list[float]]] = {}
    for sp, pos in zip(seed_structure.species, seed_structure.fractional_positions, strict=True):
        if is_muon_label(sp):
            continue
        seed_by_species.setdefault(str(sp).strip().casefold(), []).append(
            [float(pos[0]), float(pos[1]), float(pos[2])]
        )
    relaxed_by_species: dict[str, list[list[float]]] = {}
    for sp, pos in zip(
        relaxed_structure.species, relaxed_structure.fractional_positions, strict=True
    ):
        if is_muon_label(sp):
            continue
        relaxed_by_species.setdefault(str(sp).strip().casefold(), []).append(
            [float(pos[0]), float(pos[1]), float(pos[2])]
        )

    if not seed_by_species or seed_by_species.keys() != relaxed_by_species.keys():
        return None
    seed_coords: list[list[float]] = []
    relaxed_coords: list[list[float]] = []
    for key in sorted(seed_by_species):
        s_list = seed_by_species[key]
        r_list = relaxed_by_species[key]
        if len(s_list) != len(r_list):
            return None
        seed_coords.extend(s_list)
        relaxed_coords.extend(r_list)

    seed_arr = np.asarray(seed_coords, dtype=float)
    relaxed_arr = np.asarray(relaxed_coords, dtype=float)
    tau0 = np.asarray(nearest_image_delta(relaxed_arr[0], seed_arr[0], relaxed_lat), dtype=float)
    residuals = np.asarray(
        [
            nearest_image_delta(relaxed_arr[i] - tau0, seed_arr[i], relaxed_lat)
            for i in range(len(seed_arr))
        ],
        dtype=float,
    )
    shift = tau0 + np.mean(residuals, axis=0)
    return (float(shift[0]), float(shift[1]), float(shift[2]))


def analyze_host_frame_muon_geometry(
    pristine_structure: Structure,
    distorted_structure: Structure,
    *,
    snap_tolerance: float = MUON_FRACTIONAL_SNAP_TOLERANCE,
    error: type[Exception] = MuonDistortionError,
) -> HostFrameMuonGeometry:
    """Compute host drift, host-frame muon position, and host displacements in one pairing pass.

    Pairs host ions of ``distorted_structure`` against ``pristine_structure``
    once via :func:`_pair_host_only` and derives the unweighted host centroid
    shift (fractional and Cartesian Å), the drift-removed host-frame muon
    fractional coordinate, and the per-atom host displacements in the pristine
    host frame.
    """

    _muon_index, muon_super = _single_muon_supercell_position(distorted_structure, error=error)
    context = _prepare_host_pairing_context(pristine_structure, distorted_structure, error=error)
    host_shift, raw_idx, raw_off = _pair_host_only(context, error=error)
    host_unit = context.host_frac_super @ context.matrix
    centered_disps_unit = (host_unit - host_shift) - (context.unit_frac[raw_idx] + raw_off)
    host_displacements_ang = centered_disps_unit @ context.unit_lattice
    max_host_displacement_ang = (
        float(np.max(np.linalg.norm(host_displacements_ang, axis=1)))
        if host_displacements_ang.size
        else 0.0
    )
    shift_ang = float(np.linalg.norm(host_shift @ context.unit_lattice))
    muon_unit = muon_super @ context.matrix
    wrapped_muon = wrap_fractional(muon_unit - host_shift, snap_tolerance=float(snap_tolerance))
    return HostFrameMuonGeometry(
        supercell_matrix=context.supercell_matrix,
        host_centroid_shift_fractional=(
            float(host_shift[0]),
            float(host_shift[1]),
            float(host_shift[2]),
        ),
        host_centroid_shift_ang=shift_ang,
        host_frame_muon_fractional=(
            float(wrapped_muon[0]),
            float(wrapped_muon[1]),
            float(wrapped_muon[2]),
        ),
        host_displacements_ang=host_displacements_ang,
        max_host_displacement_ang=max_host_displacement_ang,
    )


def host_centroid_shift_fractional(
    pristine_structure: Structure,
    distorted_structure: Structure,
    *,
    error: type[Exception] = MuonDistortionError,
) -> tuple[float, float, float]:
    """Return the unweighted host-ion centroid shift in pristine host fractional coordinates.

    Pairs host ions of ``distorted_structure`` (ignoring any muon markers) with
    their nearest same-species pristine sites in Cartesian distance over
    ``{-1, 0, +1}^3`` lattice shifts and returns the unweighted mean host
    displacement folded to its shortest host-lattice image.
    """

    context = _prepare_host_pairing_context(pristine_structure, distorted_structure, error=error)
    shift, _idx, _off = _pair_host_only(context, error=error)
    return (float(shift[0]), float(shift[1]), float(shift[2]))


def host_frame_muon_fractional(
    pristine_structure: Structure,
    distorted_structure: Structure,
    *,
    snap_tolerance: float = MUON_FRACTIONAL_SNAP_TOLERANCE,
    error: type[Exception] = MuonDistortionError,
) -> tuple[float, float, float]:
    """Return the relaxed muon position in the drift-removed pristine host fractional frame.

    Removes :func:`host_centroid_shift_fractional` from the muon's raw pristine-host
    fractional coordinate and wraps into ``[0, 1)^3``.
    """

    _muon_index, muon_super = _single_muon_supercell_position(distorted_structure, error=error)
    context = _prepare_host_pairing_context(pristine_structure, distorted_structure, error=error)
    shift, _idx, _off = _pair_host_only(context, error=error)
    muon_unit = muon_super @ context.matrix
    wrapped = wrap_fractional(muon_unit - shift, snap_tolerance=float(snap_tolerance))
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def map_muon_distortion(
    pristine_structure: Structure,
    distorted_structure: Structure,
    muon_position: Sequence[float],
    *,
    muon_tolerance_ang: float = DEFAULT_MUON_TOLERANCE_ANG,
    snap_tolerance: float = MUON_FRACTIONAL_SNAP_TOLERANCE,
    coordinate_frame: Literal["auto", "host", "raw"] = "auto",
    error: type[Exception] = MuonDistortionError,
) -> MuonDistortion:
    """Pair the host ions of a relaxed muon supercell with their pristine sites.

    ``muon_position`` is the selected site in fractional coordinates of the
    pristine host cell. ``coordinate_frame`` controls how ``muon_position`` is
    interpreted:

    - ``"host"`` treats ``muon_position`` as already expressed in the pristine
      host frame;
    - ``"raw"`` treats ``muon_position`` as a raw folded coordinate from
      ``distorted_structure`` and shifts it into the pristine host frame by
      subtracting :func:`host_centroid_shift_fractional` (the same conversion
      used by :func:`host_frame_muon_fractional`);
    - ``"auto"`` (default) uses ``"raw"`` when ``muon_position`` matches the raw
      drifted muon more closely than the host-frame muon and either the
      host-frame offset exceeds ``muon_tolerance_ang`` or removing the host
      centroid shift strictly reduces the median per-atom host displacement
      magnitude, and ``"host"`` otherwise.

    ``distorted_structure`` is the relaxed supercell with exactly one muon
    marker. Host atoms are paired first to remove any rigid cell drift before
    validating the muon offset. Every validation failure raises ``error``.
    """

    if coordinate_frame not in ("auto", "host", "raw"):
        raise error(
            f"Unsupported coordinate_frame {coordinate_frame!r}; expected 'auto', 'host', or 'raw'."
        )

    # Validate host atoms and single muon marker before supercell detection so
    # callers receive specific diagnostic errors in deterministic order.
    unit_symbols_check, _unit_frac_check, _unit_rows_check = _host_sites(
        pristine_structure, error=error
    )
    if not unit_symbols_check:
        raise error("Pristine structure does not contain any host atoms.")
    _muon_index, muon_super = _single_muon_supercell_position(distorted_structure, error=error)

    context = _prepare_host_pairing_context(pristine_structure, distorted_structure, error=error)
    matrix = context.matrix
    unit_lattice = context.unit_lattice
    supercell_lattice = context.supercell_lattice

    # Pair host atoms first and extract the unweighted rigid host-ion centroid shift.
    host_shift, raw_idx, raw_off = _pair_host_only(context, error=error)
    host_unit = context.host_frac_super @ matrix
    centered_disps = (host_unit - host_shift) - (context.unit_frac[raw_idx] + raw_off)

    muon_unit_raw = muon_super @ matrix
    raw_muon_wrapped = wrap_fractional(muon_unit_raw, snap_tolerance=float(snap_tolerance))
    host_frame_muon_unwrapped = muon_unit_raw - host_shift
    host_frame_muon_wrapped = wrap_fractional(
        host_frame_muon_unwrapped, snap_tolerance=float(snap_tolerance)
    )

    site_input = np.asarray(
        wrap_fractional(
            np.asarray(muon_position, dtype=float).reshape(3),
            snap_tolerance=float(snap_tolerance),
        ),
        dtype=float,
    )
    delta_host_frame = np.asarray(
        nearest_image_delta(host_frame_muon_unwrapped, site_input, unit_lattice),
        dtype=float,
    )
    offset_host_frame = float(np.linalg.norm(delta_host_frame @ unit_lattice))
    delta_raw = np.asarray(
        nearest_image_delta(muon_unit_raw, site_input, unit_lattice),
        dtype=float,
    )
    offset_raw = float(np.linalg.norm(delta_raw @ unit_lattice))

    if coordinate_frame == "raw":
        use_raw_frame = True
    elif coordinate_frame == "host":
        use_raw_frame = False
    else:
        bulk_drifted = _host_has_bulk_drift(centered_disps, host_shift, unit_lattice)
        use_raw_frame = offset_raw + 1e-12 < offset_host_frame and (
            offset_host_frame > float(muon_tolerance_ang) or bulk_drifted
        )

    # Use one centroid-shift frame conversion (matching host_frame_muon_fractional)
    # whenever converting a raw-frame site into the pristine host frame.
    if use_raw_frame:
        site = np.asarray(
            wrap_fractional(site_input - host_shift, snap_tolerance=float(snap_tolerance)),
            dtype=float,
        )
        muon_delta_to_site = np.asarray(
            nearest_image_delta(host_frame_muon_unwrapped, site, unit_lattice),
            dtype=float,
        )
        muon_offset = float(np.linalg.norm(muon_delta_to_site @ unit_lattice))
    else:
        site = site_input
        muon_delta_to_site = delta_host_frame
        muon_offset = offset_host_frame

    if muon_offset > float(muon_tolerance_ang):
        raise error(
            f"The selected muon site is {muon_offset:.3f} Å from the muon in the distorted structure; "
            "choose the site that structure was relaxed from."
        )

    muon_cell_shift = np.rint(host_frame_muon_unwrapped - (site + muon_delta_to_site))
    muon_unit_aligned = muon_unit_raw - muon_cell_shift

    # Express host ions in the Cartesian nearest-image supercell centred on the relaxed muon.
    relative_super = nearest_image_deltas(
        np.broadcast_to(muon_super, context.host_frac_super.shape),
        context.host_frac_super,
        supercell_lattice,
    )
    displaced_unit = muon_unit_aligned + relative_super @ matrix

    host_indices, cell_offsets = _nearest_pristine_sites(
        displaced_unit - host_shift,
        context.host_symbols,
        context.unit_frac,
        context.unit_symbols,
        unit_lattice,
    )
    _check_one_to_one(host_indices, cell_offsets, matrix, error=error)

    pristine_unit = context.unit_frac[host_indices] + cell_offsets
    pristine_vectors = (pristine_unit - site) @ unit_lattice
    distorted_vectors = (displaced_unit - muon_unit_aligned) @ unit_lattice
    pristine_relative_super = (pristine_unit - site) @ np.linalg.inv(matrix)
    unwrapped = int(np.count_nonzero(np.any(np.round(pristine_relative_super) != 0.0, axis=1)))

    return MuonDistortion(
        supercell_matrix=context.supercell_matrix,
        supercell_lattice=supercell_lattice,
        muon_fractional=(float(site[0]), float(site[1]), float(site[2])),
        muon_offset_ang=muon_offset,
        symbols=tuple(context.host_symbols),
        atom_indices=context.unit_rows[host_indices],
        cell_offsets=cell_offsets,
        pristine_vectors=pristine_vectors,
        distorted_vectors=distorted_vectors,
        n_atoms_unwrapped=unwrapped,
        raw_muon_fractional=(
            float(raw_muon_wrapped[0]),
            float(raw_muon_wrapped[1]),
            float(raw_muon_wrapped[2]),
        ),
        host_frame_muon_fractional=(
            float(host_frame_muon_wrapped[0]),
            float(host_frame_muon_wrapped[1]),
            float(host_frame_muon_wrapped[2]),
        ),
        host_centroid_shift_fractional=(
            float(host_shift[0]),
            float(host_shift[1]),
            float(host_shift[2]),
        ),
    )


def equivalent_site_distortion(
    pristine_structure: Structure,
    distortion: MuonDistortion,
    muon_position: Sequence[float],
    *,
    tolerance: float = 1e-3,
    operation: tuple[np.ndarray, np.ndarray] | None = None,
    error: type[Exception] = MuonDistortionError,
) -> MuonDistortion:
    """Carry ``distortion`` to a symmetry-equivalent muon site of the pristine host.

    The host symmetry operation that maps the original site onto
    ``muon_position`` rotates the displacement pattern and relabels the pristine
    sites. When ``operation`` is supplied as ``(rotation, translation)`` from
    the orbit generator, that exact operation is applied directly instead of
    rematching coordinates within ``tolerance`` (fractional). Magnetic moments
    are not part of the host symmetry, so callers evaluate them at the relabelled
    sites.
    """

    source = np.asarray(distortion.muon_fractional, dtype=float)
    candidate_shifts: list[np.ndarray] = []
    host_shift = np.asarray(distortion.host_centroid_shift_fractional, dtype=float)
    if np.any(np.abs(host_shift) > 1e-12):
        candidate_shifts.append(host_shift)
    if distortion.raw_muon_fractional is not None:
        raw_delta = np.asarray(distortion.raw_muon_fractional, dtype=float) - source
        raw_delta = raw_delta - np.rint(raw_delta)
        if np.any(np.abs(raw_delta) > 1e-12) and not any(
            np.allclose(raw_delta, prev, atol=1e-12) for prev in candidate_shifts
        ):
            candidate_shifts.append(raw_delta)
    if operation is not None:
        target = np.asarray(
            wrap_fractional(np.asarray(muon_position, dtype=float).reshape(3), snap_tolerance=1e-12)
        )
        rotation = np.asarray(operation[0], dtype=float)
        translation = np.asarray(operation[1], dtype=float)
        image = source @ rotation.T + translation
        delta = target - image
        shift = np.round(delta)
        if np.any(np.abs(delta - shift) > 1e-5):
            for drift in candidate_shifts:
                target_host = np.asarray(
                    wrap_fractional(target - drift @ rotation.T, snap_tolerance=1e-12),
                    dtype=float,
                )
                delta_host = target_host - image
                shift_host = np.round(delta_host)
                if np.all(np.abs(delta_host - shift_host) <= 1e-5):
                    target = target_host
                    delta = delta_host
                    shift = shift_host
                    break
        if np.any(np.abs(delta - shift) > 1e-5):
            raise error(
                "The supplied symmetry operation does not map the distorted structure's site "
                "onto the requested muon position."
            )
        total_translation = translation + shift
        if (
            np.allclose(rotation, np.eye(3), atol=1e-12)
            and np.allclose(total_translation, 0.0, atol=1e-12)
            and np.allclose(source, target, atol=1e-12)
        ):
            return distortion
        return _apply_operation(
            pristine_structure,
            distortion,
            rotation,
            total_translation,
            target,
            error=error,
        )
    target = np.asarray(
        wrap_fractional(
            np.asarray(muon_position, dtype=float).reshape(3),
            snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE,
        )
    )
    if _same_fractional(source, target, tolerance):
        return distortion
    for drift in candidate_shifts:
        raw_source = np.asarray(
            wrap_fractional(source + drift, snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE),
            dtype=float,
        )
        if _same_fractional(raw_source, target, tolerance):
            return distortion
    cell = spglib_cell(pristine_structure)
    if cell is None:
        raise error("spglib could not determine symmetry operations: a species is not an element")
    operations = symmetry_operations(cell, symprec=SYMMETRY_TOLERANCE_ANG)
    if operations is None:
        raise error("spglib could not determine symmetry operations")
    rotations, translations = operations
    images = operation_images(source, rotations, translations)
    for index, image in enumerate(images):
        if _same_fractional(image, target, tolerance):
            return _apply_operation(
                pristine_structure,
                distortion,
                np.asarray(rotations[index], dtype=float),
                np.asarray(translations[index], dtype=float) + np.round(target - image),
                target,
                error=error,
            )
    for drift in candidate_shifts:
        raw_source = np.asarray(wrap_fractional(source + drift, snap_tolerance=1e-12), dtype=float)
        raw_images = operation_images(raw_source, rotations, translations)
        for index, raw_image in enumerate(raw_images):
            if _same_fractional(raw_image, target, tolerance):
                target_host = np.asarray(
                    wrap_fractional(images[index], snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE),
                    dtype=float,
                )
                return _apply_operation(
                    pristine_structure,
                    distortion,
                    np.asarray(rotations[index], dtype=float),
                    np.asarray(translations[index], dtype=float)
                    + np.round(target_host - images[index]),
                    target_host,
                    error=error,
                )
    raise error(
        "The requested muon site is not symmetry-equivalent to the distorted structure's site."
    )


def _apply_operation(
    pristine_structure: Structure,
    distortion: MuonDistortion,
    rotation: np.ndarray,
    translation: np.ndarray,
    target: np.ndarray,
    *,
    error: type[Exception],
) -> MuonDistortion:
    lattice = np.asarray(pristine_structure.lattice_vectors, dtype=float)
    unit_symbols, unit_frac, unit_rows = _host_sites(pristine_structure, error=error)
    cartesian_rotation = np.linalg.inv(lattice) @ rotation.T @ lattice

    structure_frac = np.asarray(pristine_structure.fractional_positions, dtype=float)
    pristine_unit = structure_frac[distortion.atom_indices] + distortion.cell_offsets
    images = pristine_unit @ rotation.T + translation
    host_indices, cell_offsets = _nearest_pristine_sites(
        images, distortion.symbols, unit_frac, unit_symbols, lattice
    )
    residual = (images - unit_frac[host_indices] - cell_offsets) @ lattice
    if np.any(np.linalg.norm(residual, axis=1) > _SYMMETRY_ATOM_TOLERANCE_ANG):
        raise error("A host symmetry operation did not map the pristine host onto itself.")
    transformed_shift = (
        np.asarray(distortion.host_centroid_shift_fractional, dtype=float) @ rotation.T
    )
    transformed_raw = (
        None
        if distortion.raw_muon_fractional is None
        else tuple(
            float(value)
            for value in wrap_fractional(
                np.asarray(distortion.raw_muon_fractional, dtype=float) @ rotation.T + translation,
                snap_tolerance=1e-12,
            )
        )
    )
    transformed_host_frame = (
        None
        if distortion.host_frame_muon_fractional is None
        else tuple(
            float(value)
            for value in wrap_fractional(
                np.asarray(distortion.host_frame_muon_fractional, dtype=float) @ rotation.T
                + translation,
                snap_tolerance=1e-12,
            )
        )
    )
    return replace(
        distortion,
        muon_fractional=(float(target[0]), float(target[1]), float(target[2])),
        atom_indices=unit_rows[host_indices],
        cell_offsets=cell_offsets,
        pristine_vectors=distortion.pristine_vectors @ cartesian_rotation,
        distorted_vectors=distortion.distorted_vectors @ cartesian_rotation,
        raw_muon_fractional=transformed_raw,
        host_frame_muon_fractional=transformed_host_frame,
        host_centroid_shift_fractional=(
            float(transformed_shift[0]),
            float(transformed_shift[1]),
            float(transformed_shift[2]),
        ),
    )


def _host_sites(
    structure: Structure, *, error: type[Exception]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return the element symbols, fractional positions and structure indices of a structure's host atoms."""

    atoms = structure_to_ase_atoms(structure, skip_muon=True, sanitize_symbols=True, error=error)
    rows = np.asarray(
        [index for index, label in enumerate(structure.species) if not is_muon_label(label)],
        dtype=int,
    )
    frac = (
        np.asarray(structure.fractional_positions, dtype=float).reshape(-1, 3)[rows].reshape(-1, 3)
    )
    return list(atoms.get_chemical_symbols()), frac, rows


def _check_composition(
    unit_symbols: Sequence[str],
    host_symbols: Sequence[str],
    determinant: int,
    *,
    error: type[Exception],
) -> None:
    foreign = sorted(set(host_symbols) - set(unit_symbols))
    if foreign:
        raise error(
            f"Pristine structure has no atoms of species '{foreign[0]}' required by the distorted structure."
        )
    for symbol in sorted(set(unit_symbols)):
        expected = determinant * sum(1 for value in unit_symbols if value == symbol)
        found = sum(1 for value in host_symbols if value == symbol)
        if found != expected:
            raise error(
                f"The distorted structure has {plural(found, f'{symbol} atom')}; its {determinant}-cell pristine "
                f"supercell has {expected}."
            )


def _nearest_pristine_sites(
    positions_unit: np.ndarray,
    symbols: Sequence[str],
    unit_frac: np.ndarray,
    unit_symbols: Sequence[str],
    lattice: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest same-species host site (atom index, lattice offset) for every position.

    Searches ``{-1, 0, +1}^3`` lattice shifts in Cartesian distance via
    :func:`~mufinder.science.lattice.nearest_image_delta_matrix` so oblique and
    triclinic cells pair accurately.
    """

    positions = np.asarray(positions_unit, dtype=float).reshape(-1, 3)
    atom_indices = np.zeros(len(symbols), dtype=int)
    cell_offsets = np.zeros((len(symbols), 3), dtype=float)
    unit_symbol_array = np.asarray(unit_symbols, dtype=object)
    by_species: dict[str, list[int]] = {}
    for row, symbol in enumerate(symbols):
        by_species.setdefault(str(symbol), []).append(row)
    for symbol, rows in by_species.items():
        candidates = np.flatnonzero(unit_symbol_array == symbol)
        row_arr = np.asarray(rows, dtype=int)
        query = positions[row_arr]
        deltas = nearest_image_delta_matrix(unit_frac[candidates], query, lattice)
        deltas_qc = np.swapaxes(deltas, 0, 1)
        distances = np.linalg.norm(deltas_qc @ lattice, axis=-1)
        best_local = np.argmin(distances, axis=1)
        chosen_candidates = candidates[best_local]
        chosen_deltas = deltas_qc[np.arange(len(row_arr)), best_local]
        chosen_offsets = np.rint(query - unit_frac[chosen_candidates] - chosen_deltas)
        atom_indices[row_arr] = chosen_candidates
        cell_offsets[row_arr] = chosen_offsets
    return atom_indices, cell_offsets


def _duplicate_pairing_count(
    atom_indices: np.ndarray,
    cell_offsets: np.ndarray,
    matrix: np.ndarray,
) -> int:
    # Two ions pair with the same pristine site when their offsets differ by a supercell translation.
    folded = np.mod(cell_offsets @ np.linalg.inv(matrix), 1.0)
    folded[np.isclose(folded, 1.0, atol=1e-6)] = 0.0
    keys = {
        (int(index), *(round(float(value), 6) for value in offset))
        for index, offset in zip(atom_indices, folded, strict=True)
    }
    return len(atom_indices) - len(keys)


def _is_one_to_one(
    atom_indices: np.ndarray,
    cell_offsets: np.ndarray,
    matrix: np.ndarray,
) -> bool:
    return _duplicate_pairing_count(atom_indices, cell_offsets, matrix) == 0


def _check_one_to_one(
    atom_indices: np.ndarray,
    cell_offsets: np.ndarray,
    matrix: np.ndarray,
    *,
    error: type[Exception],
) -> None:
    duplicates = _duplicate_pairing_count(atom_indices, cell_offsets, matrix)
    if duplicates:
        raise error(
            f"The distorted-to-pristine atom mapping is not one-to-one: {plural(duplicates, 'displaced atom shares', 'displaced atoms share')} a "
            "pristine site. Check that the distorted structure was relaxed from this host."
        )


def _same_fractional(left: np.ndarray, right: np.ndarray, tolerance: float) -> bool:
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return bool(np.all(np.abs(delta - np.round(delta)) <= float(tolerance)))


def pair_seed_host_ions_to_base(
    seed_host_positions: np.ndarray,
    seed_host_keys: Sequence[str],
    base_positions: np.ndarray,
    base_keys: Sequence[str],
    base_lattice: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """Return ``(seed_for_base, shift_super)`` pairing seed host ions onto ``base`` in supercell frame.

    Uses rare-species trial shifts (identical in spirit to ``_pair_host_only``)
    and per-species Hungarian assignment so species-grouped CASTEP ``.ts`` or
    ``-out.cell`` structures with arbitrary rigid host drift map 1-to-1 onto
    ``base``'s canonical atom order and origin.
    """

    from scipy.optimize import linear_sum_assignment

    n_host = len(base_keys)
    base_by_key: dict[str, list[int]] = {}
    seed_by_key: dict[str, list[int]] = {}
    for idx, key in enumerate(base_keys):
        base_by_key.setdefault(key, []).append(idx)
    for idx, key in enumerate(seed_host_keys):
        seed_by_key.setdefault(key, []).append(idx)

    rare_key = min(base_by_key, key=lambda key: len(base_by_key[key]))
    ref_seed = seed_by_key[rare_key][0]
    trial_shifts: list[np.ndarray] = [np.zeros(3, dtype=float)]
    for base_idx in base_by_key[rare_key]:
        candidate = np.asarray(
            nearest_image_delta(
                seed_host_positions[ref_seed], base_positions[base_idx], base_lattice
            ),
            dtype=float,
        )
        if not any(np.allclose(candidate, existing, atol=1e-9) for existing in trial_shifts):
            trial_shifts.append(candidate)

    zero = np.zeros(3, dtype=float)
    trials: list[tuple[float, float, list[int], np.ndarray]] = []
    for tau in trial_shifts:
        shift = tau.copy()
        seed_for_base = [0] * n_host
        for _ in range(3):
            for key, b_indices in base_by_key.items():
                s_indices = seed_by_key[key]
                b_arr = np.asarray(b_indices, dtype=int)
                s_arr = np.asarray(s_indices, dtype=int)
                if len(b_indices) == 1:
                    seed_for_base[b_indices[0]] = s_indices[0]
                    continue
                costs = nearest_image_distance_matrix(
                    seed_host_positions[s_arr] - shift, base_positions[b_arr], base_lattice
                )
                row_ids, col_ids = linear_sum_assignment(costs)
                for row_id, col_id in zip(row_ids, col_ids, strict=True):
                    seed_for_base[b_indices[int(col_id)]] = s_indices[int(row_id)]
            deltas = np.asarray(
                [
                    nearest_image_delta(
                        seed_host_positions[seed_for_base[b_idx]] - shift,
                        base_positions[b_idx],
                        base_lattice,
                    )
                    for b_idx in range(n_host)
                ],
                dtype=float,
            )
            shift = np.asarray(
                nearest_image_delta(shift + np.mean(deltas, axis=0), zero, base_lattice),
                dtype=float,
            )
        final_deltas = np.asarray(
            [
                nearest_image_delta(
                    seed_host_positions[seed_for_base[b_idx]] - shift,
                    base_positions[b_idx],
                    base_lattice,
                )
                for b_idx in range(n_host)
            ],
            dtype=float,
        )
        rms_ang = float(np.sqrt(np.mean(np.sum((final_deltas @ base_lattice) ** 2, axis=1))))
        shift_norm_ang = float(np.linalg.norm(shift @ base_lattice))
        trials.append((rms_ang, shift_norm_ang, list(seed_for_base), shift))

    min_rms = min(item[0] for item in trials)
    best = min(
        (item for item in trials if item[0] <= min_rms + 1e-3),
        key=lambda item: (item[1], item[0]),
    )
    return best[2], best[3]
