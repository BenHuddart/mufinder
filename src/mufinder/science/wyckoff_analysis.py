"""Wyckoff-site assignment helpers for relaxed muon clusters."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from mufinder.domain.magnetic_properties import (
    has_nonzero_spins,
    magnetic_moments_are_collinear,
)
from mufinder.domain.models import Structure
from mufinder.science.ase_bridge import is_muon_label
from mufinder.science.lattice import (
    deduplicate_periodic_positions,
    fractional_to_cartesian,
    lattice_frac_to_cart,
    lattice_matrix,
    minimum_image_distance,
    minimum_image_distance_matrix,
    nearest_image_delta,
    nearest_image_distance_matrix,
    wrap_fractional,
)
from mufinder.science.relaxation_analysis import (
    RelaxationClusterSummary,
    RelaxedMuonSite,
    _wrap_fractional,
    anchored_sites,
    normalize_site_energies,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    SymmetryOperations,
    get_crystal_symmetry_dataset,
    operation_images,
    species_element_symbol,
    spglib_cell,
    symmetry_operations,
    symmetry_orbit,
)


@dataclass(frozen=True, slots=True)
class WyckoffSiteMatch:
    """Best Wyckoff-site match for one relaxed-muon cluster."""

    matched: bool
    label: str
    fractional_position: tuple[float, float, float] | None
    cartesian_position_ang: tuple[float, float, float] | None
    multiplicity: int | None
    letter: str | None
    space_group_number: int | None
    space_group_symbol: str | None
    site_symmetry_symbol: str | None
    max_distance_ang: float | None
    mean_distance_ang: float | None
    occupied: bool
    special: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClusterWyckoffAssignment:
    """Wyckoff assignment for one structural-relaxation cluster."""

    cluster_index: int
    match: WyckoffSiteMatch


@dataclass(frozen=True, slots=True)
class SymmetryLocus:
    """Affine fixed-point locus of a set of crystal symmetry operations.

    ``dimension`` is the invariant-subspace dimension ``d in {0, 1, 2, 3}``.
    ``basis_cartesian`` has shape ``(d, 3)`` with orthonormal tangent rows and
    ``constraint_normals_cartesian`` has shape ``(3 - d, 3)`` with orthonormal
    normal rows in the lattice's actual Cartesian metric.
    """

    dimension: int
    fractional_position: tuple[float, float, float]
    cartesian_position_ang: tuple[float, float, float]
    distance_ang: float
    basis_cartesian: np.ndarray
    constraint_normals_cartesian: np.ndarray
    operation_count: int


@dataclass(frozen=True, slots=True)
class _CandidateLabel:
    label: str
    multiplicity: int
    letter: str
    site_symmetry_symbol: str | None
    space_group_number: int
    space_group_symbol: str


def _deduplicate_positions(
    positions: Sequence[Sequence[float]] | np.ndarray,
    lattice: Sequence[Sequence[float]],
    *,
    tolerance_ang: float,
) -> tuple[tuple[float, float, float], ...]:
    return _as_tuples(deduplicate_periodic_positions(positions, lattice, tolerance=tolerance_ang))


def _as_tuples(positions: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (float(position[0]), float(position[1]), float(position[2])) for position in positions
    )


def _dummy_atomic_number(host_numbers: Sequence[int]) -> int:
    used = {int(number) for number in host_numbers}
    for number in range(118, 0, -1):
        if number not in used:
            return number
    return 0


def _label_candidate(
    host_cell: tuple[np.ndarray, np.ndarray, np.ndarray],
    orbit: Sequence[Sequence[float]],
    *,
    symprec: float,
) -> _CandidateLabel | None:
    lattice, host_positions, host_numbers = host_cell
    dummy_number = _dummy_atomic_number(host_numbers)
    positions = np.vstack([host_positions, np.asarray(orbit, dtype=float)])
    numbers = np.asarray([*host_numbers.tolist(), *([dummy_number] * len(orbit))], dtype=int)
    dataset = get_crystal_symmetry_dataset(
        (lattice, positions, numbers),
        symprec=float(symprec),
    )
    if dataset is None:
        return None
    offset = len(host_positions)
    letters = [str(value) for value in dataset.wyckoffs[offset:]]
    if not letters:
        return None
    letter = letters[0]
    site_symbols = [str(value) for value in dataset.site_symmetry_symbols[offset:]]
    site_symbol = site_symbols[0] if site_symbols else None
    return _CandidateLabel(
        label=f"{len(orbit)}{letter}",
        multiplicity=len(orbit),
        letter=letter,
        site_symmetry_symbol=site_symbol,
        space_group_number=int(dataset.number),
        space_group_symbol=str(dataset.international),
    )


def _orbit_is_occupied(
    orbit: Sequence[Sequence[float]],
    host_positions: Sequence[Sequence[float]] | np.ndarray,
    lattice: Sequence[Sequence[float]],
    *,
    tolerance_ang: float,
) -> bool:
    if len(orbit) == 0 or len(host_positions) == 0:
        return False
    distances = nearest_image_distance_matrix(orbit, host_positions, lattice)
    return bool(np.any(distances <= float(tolerance_ang)))


_PROJECTION_RESIDUAL_TOLERANCE = 1e-5
_ZERO_ROW_NORM_TOLERANCE = 1e-12
_ZERO_ROW_RHS_TOLERANCE = 1e-8
# The batched pair screen only decides which pairs are worth projecting exactly, so it
# keeps anything within this slack of the exact acceptance thresholds.
_PAIR_SCREEN_SLACK = 1e-6
_BRANCH_SHIFT_OFFSETS = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=float,
)
_GROUP_CLOSURE_MAX_ORDER = 1024
_DEFAULT_SPIN_RELATIVE_TOLERANCE = 0.05


def _project_to_constraints(
    reference: Sequence[float],
    constraints: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float, float] | None:
    point = np.asarray(reference, dtype=float)
    rows: list[np.ndarray] = []
    values: list[float] = []
    for rotation, translation in constraints:
        n = np.round(np.dot(rotation, point) + translation - point)
        matrix = rotation - np.eye(3)
        rhs = n - translation
        for row, value in zip(matrix, rhs, strict=True):
            if np.linalg.norm(row) <= _ZERO_ROW_NORM_TOLERANCE:
                if abs(float(value)) > _ZERO_ROW_RHS_TOLERANCE:
                    return None
                continue
            rows.append(np.asarray(row, dtype=float))
            values.append(float(value))
    if not rows:
        return None
    a = np.vstack(rows)
    b = np.asarray(values, dtype=float)
    correction = a.T @ np.linalg.pinv(a @ a.T) @ (a @ point - b)
    projected = point - correction
    residual = np.linalg.norm(a @ projected - b)
    if not np.isfinite(residual) or residual > _PROJECTION_RESIDUAL_TOLERANCE:
        return None
    return _wrap_fractional(projected)


def _normalize_operations(
    operations: SymmetryOperations | Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert stacked ``(rotations, translations)`` or pairs into ``[(R, t), ...]``."""

    if isinstance(operations, tuple) and len(operations) == 2:
        first, second = operations
        if (
            isinstance(first, np.ndarray)
            and first.ndim == 3
            and isinstance(second, np.ndarray)
            and second.ndim == 2
        ):
            return [
                (np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float))
                for rotation, translation in zip(first, second, strict=True)
            ]
        if (
            isinstance(first, Sequence)
            and isinstance(second, Sequence)
            and not isinstance(first, (str, bytes))
            and not isinstance(second, (str, bytes))
            and len(first) == len(second)
        ):
            if len(first) == 0:
                return []
            first_elem = np.asarray(first[0], dtype=float)
            second_elem = np.asarray(second[0], dtype=float)
            if first_elem.shape == (3, 3) and second_elem.shape == (3,):
                return [
                    (np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float))
                    for rotation, translation in zip(first, second, strict=True)
                ]
    normalized: list[tuple[np.ndarray, np.ndarray]] = []
    for item in operations:
        rotation, translation = item
        rot_arr = np.asarray(rotation, dtype=float)
        trans_arr = np.asarray(translation, dtype=float)
        if rot_arr.shape != (3, 3) or trans_arr.shape != (3,):
            raise ValueError("Each symmetry operation must be a (3x3 rotation, 3-vector) pair.")
        normalized.append((rot_arr, trans_arr))
    return normalized


def _canonicalize_basis_rows(rows: np.ndarray) -> np.ndarray:
    """Return a read-only copy of orthonormal basis rows with deterministic sign."""

    result = np.array(rows, dtype=float).reshape(-1, 3)
    for row in result:
        significant = np.flatnonzero(np.abs(row) > 1e-9)
        pivot = int(significant[0]) if significant.size else int(np.argmax(np.abs(row)))
        if row[pivot] < 0.0:
            row *= -1.0
    result.setflags(write=False)
    return result


def _wrap_fractional_clean(position: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    wrapped = wrap_fractional(position, snap_tolerance=1e-12)
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _single_operation_branches(
    point: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    lattice: np.ndarray,
    inv_lattice_t: np.ndarray,
    *,
    residual_tolerance: float,
) -> tuple[int, list[np.ndarray]] | None:
    """Return ``(rank, valid_shifts)`` for one non-identity operation near ``point``.

    Searches ``n in round(R p + t - p) + {-1, 0, +1}^3`` and rejects any branch
    where a zero row of ``R - I`` has ``|n_i - t_i| > 1e-8`` or where the linear
    system ``(R - I) x = n - t`` is inconsistent (glides, screws).
    """

    matrix = rotation - np.eye(3)
    zero_rows = np.linalg.norm(matrix, axis=-1) <= _ZERO_ROW_NORM_TOLERANCE
    for index in np.flatnonzero(zero_rows):
        if (
            abs(float(translation[index]) - round(float(translation[index])))
            > _ZERO_ROW_RHS_TOLERANCE
        ):
            return None

    m_cart = matrix @ inv_lattice_t
    u, singular_values, vt = np.linalg.svd(m_cart, full_matrices=True)
    cutoff = max(1e-10, 1e-10 * float(singular_values[0])) if singular_values.size else 1e-10
    rank = int(np.count_nonzero(singular_values > cutoff))
    if rank == 0:
        return (0, [])

    u_r = u[:, :rank]
    s_r = singular_values[:rank]
    vt_r = vt[:rank, :]
    r_point = point @ lattice

    n0 = np.round(rotation @ point + translation - point)
    shifts = n0[None, :] + _BRANCH_SHIFT_OFFSETS
    for index in np.flatnonzero(zero_rows):
        shifts = shifts[np.abs(shifts[:, index] - translation[index]) <= _ZERO_ROW_RHS_TOLERANCE]
    if shifts.size == 0:
        return None

    valid: list[np.ndarray] = []
    for shift in shifts:
        rhs = shift - translation
        misfit = m_cart @ r_point - rhs
        r_proj = r_point - vt_r.T @ ((u_r.T @ misfit) / s_r)
        residual = float(np.linalg.norm(m_cart @ r_proj - rhs))
        if np.isfinite(residual) and residual <= residual_tolerance:
            valid.append(np.asarray(shift, dtype=float))
    if not valid:
        return None
    return (rank, valid)


def _solve_cartesian_projection(
    r_point: np.ndarray,
    a_cart: np.ndarray,
    b_values: np.ndarray,
    u_r: np.ndarray,
    s_r: np.ndarray,
    vt_r: np.ndarray,
    *,
    residual_tolerance: float,
) -> np.ndarray | None:
    misfit = a_cart @ r_point - b_values
    r_proj = r_point - vt_r.T @ ((u_r.T @ misfit) / s_r)
    residual = float(np.linalg.norm(a_cart @ r_proj - b_values))
    if not np.isfinite(residual) or residual > residual_tolerance:
        return None
    return r_proj


def project_to_symmetry_locus(
    reference_fractional: Sequence[float],
    operations: SymmetryOperations | Sequence[tuple[np.ndarray, np.ndarray]],
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    residual_tolerance: float = 1e-6,
) -> SymmetryLocus | None:
    """Project ``reference_fractional`` onto the fixed-point locus of ``operations``.

    Searches periodic shift branches ``n in round(R p + t - p) + {-1, 0, +1}^3``
    for each operation, rejects inconsistent zero-row and glide/screw branches,
    and computes the minimum-distance projection plus orthonormal tangent and
    normal bases in the actual Cartesian metric of ``lattice_vectors``.
    Returns ``None`` when ``operations`` have no common fixed-point locus.
    """

    point = np.asarray(reference_fractional, dtype=float).reshape(3)
    lattice = lattice_matrix(lattice_vectors)
    inv_lattice = np.linalg.inv(lattice)
    inv_lattice_t = inv_lattice.T
    normalized = _normalize_operations(operations)
    r_point = point @ lattice

    non_identity: list[tuple[np.ndarray, np.ndarray, int, list[np.ndarray]]] = []
    identity = np.eye(3)
    for rotation, translation in normalized:
        if np.allclose(rotation, identity, atol=_ZERO_ROW_NORM_TOLERANCE):
            if np.any(np.abs(translation - np.round(translation)) > _ZERO_ROW_RHS_TOLERANCE):
                return None
            continue
        branch_info = _single_operation_branches(
            point,
            rotation,
            translation,
            lattice,
            inv_lattice_t,
            residual_tolerance=residual_tolerance,
        )
        if branch_info is None:
            return None
        rank, valid_shifts = branch_info
        if rank > 0:
            non_identity.append((rotation, translation, rank, valid_shifts))

    if not non_identity:
        wrapped = _wrap_fractional_clean(point)
        basis = np.eye(3, dtype=float)
        basis.setflags(write=False)
        normals = np.empty((0, 3), dtype=float)
        normals.setflags(write=False)
        return SymmetryLocus(
            dimension=3,
            fractional_position=wrapped,
            cartesian_position_ang=tuple(
                float(v) for v in fractional_to_cartesian(wrapped, lattice)
            ),
            distance_ang=0.0,
            basis_cartesian=basis,
            constraint_normals_cartesian=normals,
            operation_count=len(normalized),
        )

    non_identity.sort(key=lambda item: (len(item[3]), -item[2]))

    a_cart = np.empty((0, 3), dtype=float)
    current_rank = 0
    subspaces: list[tuple[np.ndarray, np.ndarray]] = [(np.empty((0,), dtype=float), r_point.copy())]
    vt_final = np.eye(3, dtype=float)

    for rotation, translation, _op_rank, valid_shifts in non_identity:
        matrix = rotation - identity
        zero_rows = np.linalg.norm(matrix, axis=-1) <= _ZERO_ROW_NORM_TOLERANCE
        m_cart = matrix @ inv_lattice_t
        candidate_a = np.vstack([a_cart, m_cart]) if a_cart.size else m_cart
        u, singular_values, vt = np.linalg.svd(candidate_a, full_matrices=True)
        cutoff = max(1e-10, 1e-10 * float(singular_values[0])) if singular_values.size else 1e-10
        new_rank = int(np.count_nonzero(singular_values > cutoff))

        if new_rank == current_rank:
            kept: list[tuple[np.ndarray, np.ndarray]] = []
            for b_vec, r_proj in subspaces:
                f_proj = r_proj @ inv_lattice
                n_check = np.round(rotation @ f_proj + translation - f_proj)
                if np.any(zero_rows & (np.abs(n_check - translation) > _ZERO_ROW_RHS_TOLERANCE)):
                    continue
                frac_err = rotation @ f_proj + translation - f_proj - n_check
                cart_err = float(np.linalg.norm(frac_err @ lattice))
                if (
                    np.isfinite(cart_err)
                    and float(np.linalg.norm(frac_err)) <= max(residual_tolerance, 1e-6)
                    and cart_err <= max(residual_tolerance, 1e-6)
                ):
                    kept.append((b_vec, r_proj))
            subspaces = kept
            if not subspaces:
                return None
            continue

        u_r = u[:, :new_rank]
        s_r = singular_values[:new_rank]
        vt_r = vt[:new_rank, :]
        next_subspaces: list[tuple[np.ndarray, np.ndarray]] = []
        for b_vec, r_proj in subspaces:
            f_proj = r_proj @ inv_lattice
            shift_candidates = list(valid_shifts)
            local_n = np.round(rotation @ f_proj + translation - f_proj)
            if not np.any(zero_rows & (np.abs(local_n - translation) > _ZERO_ROW_RHS_TOLERANCE)):
                if not any(
                    np.allclose(local_n, existing, atol=1e-9) for existing in shift_candidates
                ):
                    shift_candidates.append(local_n)
            for shift in shift_candidates:
                new_b = (
                    np.concatenate([b_vec, shift - translation])
                    if b_vec.size
                    else (shift - translation)
                )
                r_new = _solve_cartesian_projection(
                    r_point,
                    candidate_a,
                    new_b,
                    u_r,
                    s_r,
                    vt_r,
                    residual_tolerance=residual_tolerance,
                )
                if r_new is None:
                    continue
                if any(
                    float(np.linalg.norm(r_new - prev_r)) <= 1e-9 for _, prev_r in next_subspaces
                ):
                    continue
                next_subspaces.append((new_b, r_new))
        if not next_subspaces:
            return None
        a_cart = candidate_a
        current_rank = new_rank
        vt_final = vt
        subspaces = next_subspaces

    best_r: np.ndarray | None = None
    best_key: tuple[float, tuple[float, float, float]] | None = None
    for _, r_proj in subspaces:
        f_proj = r_proj @ inv_lattice
        ok = True
        for rotation, translation, _, _ in non_identity:
            image = rotation @ f_proj + translation
            n_check = np.round(image - f_proj)
            if float(np.linalg.norm((image - f_proj - n_check) @ lattice)) > max(
                residual_tolerance, 1e-6
            ):
                ok = False
                break
        if not ok:
            continue
        distance = float(np.linalg.norm(r_proj - r_point))
        wrapped = _wrap_fractional_clean(f_proj)
        key = (round(distance, 12), wrapped)
        if best_key is None or key < best_key:
            best_key = key
            best_r = r_proj

    if best_r is None:
        return None

    distance_ang = float(np.linalg.norm(best_r - r_point))
    wrapped = _wrap_fractional_clean(best_r @ inv_lattice)
    dimension = 3 - current_rank
    normals = _canonicalize_basis_rows(vt_final[:current_rank, :])
    basis = _canonicalize_basis_rows(vt_final[current_rank:, :])
    return SymmetryLocus(
        dimension=dimension,
        fractional_position=wrapped,
        cartesian_position_ang=tuple(float(v) for v in fractional_to_cartesian(wrapped, lattice)),
        distance_ang=distance_ang,
        basis_cartesian=basis,
        constraint_normals_cartesian=normals,
        operation_count=len(normalized),
    )


def _non_identity_operations(
    rotations: Sequence[np.ndarray],
    translations: Sequence[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    operations: list[tuple[np.ndarray, np.ndarray]] = []
    identity = np.eye(3)
    for rotation, translation in zip(rotations, translations, strict=False):
        is_identity = np.allclose(rotation, identity) and np.allclose(
            translation - np.round(translation), 0.0
        )
        if not is_identity:
            operations.append((rotation, translation))
    return operations


def _batched_pseudo_inverse(matrices: np.ndarray) -> np.ndarray:
    u, singular_values, vt = np.linalg.svd(matrices)
    cutoff = 1e-10 * np.max(singular_values, axis=-1, keepdims=True)
    inverse = np.divide(
        1.0, singular_values, out=np.zeros_like(singular_values), where=singular_values > cutoff
    )
    return np.swapaxes(vt, -1, -2) @ (inverse[..., :, None] * np.swapaxes(u, -1, -2))


def _screen_operation_pairs(
    point: np.ndarray,
    operations: Sequence[tuple[np.ndarray, np.ndarray]],
    lattice: Sequence[Sequence[float]],
    *,
    cutoff_ang: float,
) -> list[tuple[int, int]]:
    """Return the operation pairs (in ``combinations`` order) whose joint projection may be accepted.

    Every pair is projected at once in NumPy. A pair is kept unless its projection is
    clearly inconsistent or clearly farther than ``cutoff_ang`` from ``point``; callers
    re-project the kept pairs with :func:`_project_to_constraints` so the accepted
    positions are bit-for-bit those of the exact per-pair projection.
    """

    count = len(operations)
    if count < 2:
        return []
    rows = np.empty((count, 3, 3), dtype=float)
    rhs = np.empty((count, 3), dtype=float)
    for index, (rotation, translation) in enumerate(operations):
        # The same integer shift ``_project_to_constraints`` picks for this operation.
        n = np.round(np.dot(rotation, point) + translation - point)
        rows[index] = rotation - np.eye(3)
        rhs[index] = n - translation
    # Zero rows of ``R - I`` must satisfy ``|n_i - t_i| <= 1e-8``; inconsistent branches
    # (glides and screws) are rejected before screening pairs.
    active = np.linalg.norm(rows, axis=-1) > _ZERO_ROW_NORM_TOLERANCE
    inconsistent_op = np.any((~active) & (np.abs(rhs) > _ZERO_ROW_RHS_TOLERANCE), axis=-1)
    rows = np.where(active[..., None], rows, 0.0)
    rhs = np.where(active, rhs, 0.0)

    left, right = np.triu_indices(count, k=1)
    a = np.concatenate([rows[left], rows[right]], axis=1)
    b = np.concatenate([rhs[left], rhs[right]], axis=1)
    a_t = np.swapaxes(a, -1, -2)
    misfit = a @ point - b
    correction = (_batched_pseudo_inverse(a_t @ a) @ (a_t @ misfit[..., None]))[..., 0]
    projected = point - correction
    residual = np.linalg.norm((a @ projected[..., None])[..., 0] - b, axis=-1)
    distance = nearest_image_distance_matrix(point, projected, lattice)[0]
    keep = (
        (~inconsistent_op[left])
        & (~inconsistent_op[right])
        & np.isfinite(residual)
        & (residual <= _PROJECTION_RESIDUAL_TOLERANCE + _PAIR_SCREEN_SLACK)
        & (distance <= cutoff_ang + _PAIR_SCREEN_SLACK)
    )
    return [(int(i), int(j)) for i, j in zip(left[keep], right[keep], strict=True)]


def _project_nearby_special_candidates(
    reference: Sequence[float],
    rotations: Sequence[np.ndarray],
    translations: Sequence[np.ndarray],
    lattice: Sequence[Sequence[float]],
    *,
    tolerance_ang: float,
) -> tuple[tuple[float, float, float], ...]:
    """Project ``reference`` onto the fixed-point loci of single operations and operation pairs.

    Gives the same result as projecting onto every operation and every pair of operations
    with :func:`_project_to_constraints`, without doing most of that work:

    * a pair that includes an operation whose own projection failed is skipped. Either that
      operation has no fixed point (no solution, so neither does the pair), or it is a pure
      translation with no constraints (the pair reproduces the other operation's single
      projection exactly, which deduplication would drop);
    * the remaining pairs are screened in one batched NumPy pass, and only those that can
      pass the residual and distance checks are projected exactly.
    """

    point = np.asarray(reference, dtype=float)
    operations = _non_identity_operations(rotations, translations)
    cutoff = max(float(tolerance_ang) * 2.0, float(tolerance_ang) + 0.1)

    candidates: list[tuple[float, float, float]] = []
    pairable: list[tuple[np.ndarray, np.ndarray]] = []
    for operation in operations:
        projected = _project_to_constraints(reference, (operation,))
        if projected is not None:
            candidates.append(projected)
            pairable.append(operation)

    for left, right in _screen_operation_pairs(point, pairable, lattice, cutoff_ang=cutoff):
        projected = _project_to_constraints(reference, (pairable[left], pairable[right]))
        if projected is not None:
            candidates.append(projected)

    if not candidates:
        return ()
    distances = nearest_image_distance_matrix([reference], candidates, lattice)[0]
    nearby = [
        candidate
        for candidate, distance in zip(candidates, distances, strict=True)
        if distance <= cutoff
    ]
    return _deduplicate_positions(nearby, lattice, tolerance_ang=1e-4)


def _cluster_reference(
    positions: Sequence[Sequence[float]],
    lattice: Sequence[Sequence[float]],
) -> tuple[float, float, float]:
    if not positions:
        return (0.0, 0.0, 0.0)
    anchor = np.asarray(_wrap_fractional(positions[0]), dtype=float)
    deltas = [
        nearest_image_delta(_wrap_fractional(position), anchor, lattice) for position in positions
    ]
    return _wrap_fractional(anchor + np.mean(np.asarray(deltas, dtype=float), axis=0))


def _cartesian_position(
    fractional: Sequence[float],
    lattice: Sequence[Sequence[float]],
) -> tuple[float, float, float]:
    return tuple(float(value) for value in lattice_frac_to_cart(fractional, lattice))


def _unavailable_match(message: str) -> WyckoffSiteMatch:
    return WyckoffSiteMatch(
        matched=False,
        label="",
        fractional_position=None,
        cartesian_position_ang=None,
        multiplicity=None,
        letter=None,
        space_group_number=None,
        space_group_symbol=None,
        site_symmetry_symbol=None,
        max_distance_ang=None,
        mean_distance_ang=None,
        occupied=False,
        special=False,
        warnings=(message,),
    )


def _match_distances_to_orbit(
    member_positions: Sequence[Sequence[float]],
    orbit: Sequence[Sequence[float]],
    lattice: Sequence[Sequence[float]],
) -> tuple[float, ...]:
    distances = nearest_image_distance_matrix(member_positions, orbit, lattice)
    return tuple(float(value) for value in distances.min(axis=1))


def assign_cluster_wyckoff_sites(
    sites: Sequence[RelaxedMuonSite],
    clusters: Sequence[RelaxationClusterSummary],
    host_structure: Structure,
    *,
    match_tolerance_ang: float = 0.25,
    occupancy_tolerance_ang: float = 0.05,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
) -> tuple[ClusterWyckoffAssignment, ...]:
    """Assign the highest-symmetry unoccupied Wyckoff site consistent with each cluster."""

    if match_tolerance_ang < 0.0:
        raise ValueError("Wyckoff match tolerance must be non-negative.")
    if occupancy_tolerance_ang < 0.0:
        raise ValueError("Wyckoff occupancy tolerance must be non-negative.")

    ordered_sites = normalize_site_energies(sites)
    labels = [0] * len(ordered_sites)
    for cluster in clusters:
        for member_index in cluster.member_indexes:
            if 0 <= int(member_index) < len(labels):
                labels[int(member_index)] = int(cluster.cluster_index)

    try:
        anchored = anchored_sites(ordered_sites, host_structure, labels, symprec=float(symprec))
    except Exception:  # noqa: BLE001 - fall back to unshifted display positions.
        anchored = tuple()

    host_cell = spglib_cell(host_structure)
    if host_cell is None:
        return tuple(
            ClusterWyckoffAssignment(
                cluster_index=int(cluster.cluster_index),
                match=_unavailable_match(
                    "Host symmetry is unavailable because one or more species are not recognised."
                ),
            )
            for cluster in clusters
        )

    lattice_array, host_positions, host_numbers = host_cell
    host_key = (
        tuple(tuple(float(value) for value in row) for row in lattice_array),
        tuple(tuple(float(value) for value in row) for row in host_positions),
        tuple(int(value) for value in host_numbers),
    )
    if symmetry_operations(host_cell, symprec=float(symprec)) is None:
        return tuple(
            ClusterWyckoffAssignment(
                cluster_index=int(cluster.cluster_index),
                match=_unavailable_match("Host symmetry could not be identified by spglib."),
            )
            for cluster in clusters
        )

    assignments: list[ClusterWyckoffAssignment] = []
    for cluster in clusters:
        member_positions: list[tuple[float, float, float]] = []
        for member_index in cluster.member_indexes:
            index = int(member_index)
            if index < 0 or index >= len(ordered_sites):
                continue
            if index < len(anchored):
                member_positions.append(anchored[index].shifted_fractional_position)
            else:
                member_positions.append(ordered_sites[index].folded_fractional_position)
        if not member_positions:
            assignments.append(
                ClusterWyckoffAssignment(
                    cluster_index=int(cluster.cluster_index),
                    match=_unavailable_match("Cluster contains no available relaxed sites."),
                )
            )
            continue
        match = _match_cluster(
            host_key,
            tuple(tuple(float(value) for value in position) for position in member_positions),
            match_tolerance_ang=float(match_tolerance_ang),
            occupancy_tolerance_ang=float(occupancy_tolerance_ang),
            symprec=float(symprec),
        )
        assignments.append(
            ClusterWyckoffAssignment(cluster_index=int(cluster.cluster_index), match=match)
        )

    return tuple(assignments)


@lru_cache(maxsize=512)
def _match_cluster(
    host_key: tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], tuple[int, ...]],
    member_positions: tuple[tuple[float, ...], ...],
    *,
    match_tolerance_ang: float,
    occupancy_tolerance_ang: float,
    symprec: float,
) -> WyckoffSiteMatch:
    """Select the Wyckoff match for one cluster's anchored member positions.

    This is a pure function of its hashable arguments, so results are cached: the
    clustering dialog re-runs the assignment on every method change, usually with many
    of the same clusters.
    """

    lattice, host_positions, host_numbers = host_key
    host_cell = (
        np.asarray(lattice, dtype=float),
        np.asarray(host_positions, dtype=float),
        np.asarray(host_numbers, dtype=int),
    )
    operations = symmetry_operations(host_cell, symprec=symprec)
    if operations is None:  # pragma: no cover - the caller checks this first.
        return _unavailable_match("Host symmetry could not be identified by spglib.")
    rotations, translations = operations
    symmetry_count = max(1, len(rotations))

    reference = _cluster_reference(member_positions, lattice)
    raw_candidates = _project_nearby_special_candidates(
        reference,
        rotations,
        translations,
        lattice,
        tolerance_ang=match_tolerance_ang,
    )
    candidates = [*raw_candidates, reference]
    # Rank every geometrically acceptable candidate first; the rank does not depend on
    # the spglib label, so only candidates in rank order need labelling, stopping at the
    # first one spglib can label. Python's sort is stable, so ties keep candidate order.
    ranked: list[
        tuple[
            tuple[float, float, float, float],
            tuple[tuple[float, float, float], ...],
            tuple[float, ...],
            float,
            float | None,
            bool,
        ]
    ] = []
    for candidate in candidates:
        orbit = _as_tuples(
            symmetry_orbit(
                candidate, operations, lattice_vectors=lattice, tolerance=max(symprec, 1e-5)
            )
        )
        if not orbit:
            continue
        distances = _match_distances_to_orbit(member_positions, orbit, lattice)
        max_distance = max(distances) if distances else None
        mean_distance = float(np.mean(distances)) if distances else None
        if max_distance is None or max_distance > match_tolerance_ang:
            continue
        if _orbit_is_occupied(
            orbit, host_positions, lattice, tolerance_ang=occupancy_tolerance_ang
        ):
            continue
        # Operations mapping the candidate onto itself (images wrapped once).
        stabilizer = int(
            np.count_nonzero(
                minimum_image_distance_matrix(
                    np.mod(operation_images(candidate, rotations, translations), 1.0),
                    [candidate],
                    lattice,
                )
                <= max(symprec * 10.0, 1e-4)
            )
        )
        special = stabilizer > 1 or len(orbit) < symmetry_count
        is_reference = minimum_image_distance(candidate, reference, lattice) <= 1e-7
        if is_reference and not special and any(item[5] for item in ranked):
            continue
        rank = (
            float(len(orbit)),
            -float(stabilizer),
            float(max_distance),
            float(mean_distance) if mean_distance is not None else 0.0,
        )
        ranked.append((rank, orbit, candidate, max_distance, mean_distance, special))

    ranked.sort(key=lambda item: item[0])
    for _, orbit, candidate, max_distance, mean_distance, special in ranked:
        label = _label_candidate(host_cell, orbit, symprec=symprec)
        if label is None:
            continue
        return WyckoffSiteMatch(
            matched=True,
            label=label.label,
            fractional_position=_wrap_fractional(candidate),
            cartesian_position_ang=_cartesian_position(candidate, lattice),
            multiplicity=label.multiplicity,
            letter=label.letter,
            space_group_number=label.space_group_number,
            space_group_symbol=label.space_group_symbol,
            site_symmetry_symbol=label.site_symmetry_symbol,
            max_distance_ang=float(max_distance),
            mean_distance_ang=float(mean_distance) if mean_distance is not None else None,
            occupied=False,
            special=bool(special),
            warnings=(),
        )
    return _unavailable_match(
        "No unoccupied Wyckoff position was consistent with every cluster member."
    )


def wyckoff_label_for_position(
    host_structure: Structure,
    fractional_position: Sequence[float],
    *,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    occupancy_tolerance_ang: float = 0.05,
) -> WyckoffSiteMatch:
    """Return the exact Wyckoff-site label for ``fractional_position`` in ``host_structure``."""

    if occupancy_tolerance_ang < 0.0:
        raise ValueError("Wyckoff occupancy tolerance must be non-negative.")
    position = _wrap_fractional_clean(fractional_position)

    host_cell = spglib_cell(host_structure)
    if host_cell is None:
        return _unavailable_match(
            "Host symmetry is unavailable because one or more species are not recognised."
        )

    lattice, host_positions, _host_numbers = host_cell
    operations = symmetry_operations(host_cell, symprec=float(symprec))
    if operations is None:
        return _unavailable_match("Host symmetry could not be identified by spglib.")
    rotations, translations = operations
    symmetry_count = max(1, len(rotations))

    orbit = _as_tuples(
        symmetry_orbit(
            position, operations, lattice_vectors=lattice, tolerance=max(float(symprec), 1e-5)
        )
    )
    if not orbit:
        return _unavailable_match("Could not construct a symmetry orbit for the position.")

    occupied = _orbit_is_occupied(
        orbit, host_positions, lattice, tolerance_ang=float(occupancy_tolerance_ang)
    )
    stabilizer = int(
        np.count_nonzero(
            minimum_image_distance_matrix(
                np.mod(operation_images(position, rotations, translations), 1.0),
                [position],
                lattice,
            )
            <= max(float(symprec) * 10.0, 1e-4)
        )
    )
    special = stabilizer > 1 or len(orbit) < symmetry_count

    label = None if occupied else _label_candidate(host_cell, orbit, symprec=float(symprec))
    if label is None and occupied:
        dataset = get_crystal_symmetry_dataset(host_cell, symprec=float(symprec))
        if dataset is not None and len(host_positions):
            distances = nearest_image_distance_matrix([position], host_positions, lattice)[0]
            nearest_index = int(np.argmin(distances))
            letter = str(dataset.wyckoffs[nearest_index])
            site_symbols = dataset.site_symmetry_symbols
            site_symbol = (
                str(site_symbols[nearest_index]) if nearest_index < len(site_symbols) else None
            )
            label = _CandidateLabel(
                label=f"{len(orbit)}{letter}",
                multiplicity=len(orbit),
                letter=letter,
                site_symmetry_symbol=site_symbol,
                space_group_number=int(dataset.number),
                space_group_symbol=str(dataset.international),
            )
    if label is None:
        return _unavailable_match("Wyckoff label could not be determined for this position.")

    return WyckoffSiteMatch(
        matched=True,
        label=label.label,
        fractional_position=position,
        cartesian_position_ang=_cartesian_position(position, lattice),
        multiplicity=label.multiplicity,
        letter=label.letter,
        space_group_number=label.space_group_number,
        space_group_symbol=label.space_group_symbol,
        site_symmetry_symbol=label.site_symmetry_symbol,
        max_distance_ang=0.0,
        mean_distance_ang=0.0,
        occupied=bool(occupied),
        special=bool(special),
        warnings=(),
    )


def _species_match_keys(species: Sequence[str]) -> list[str]:
    keys: list[str] = []
    for label in species:
        if is_muon_label(label):
            keys.append("__muon__")
        else:
            element = species_element_symbol(label)
            keys.append(element if element is not None else str(label).strip())
    return keys


def _pair_atoms_under_operation(
    positions: np.ndarray,
    species_keys: Sequence[str],
    rotation: np.ndarray,
    translation: np.ndarray,
    lattice: np.ndarray,
) -> list[int]:
    """Return bijection ``perm`` mapping atom ``i`` to same-species atom near ``R f_i + t``."""

    mapped = positions @ rotation.T + translation
    permutation = [-1] * len(positions)
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(species_keys):
        groups.setdefault(key, []).append(index)
    for indices in groups.values():
        if len(indices) == 1:
            permutation[indices[0]] = indices[0]
            continue
        idx_arr = np.asarray(indices, dtype=int)
        costs = nearest_image_distance_matrix(mapped[idx_arr], positions[idx_arr], lattice)
        row_ids, col_ids = linear_sum_assignment(costs)
        for row_id, col_id in zip(row_ids, col_ids, strict=True):
            permutation[indices[int(row_id)]] = indices[int(col_id)]
    return permutation


def _collinear_structure_spins(structure: Structure) -> np.ndarray | None:
    raw = structure.properties.get("atomic_spins")
    if not isinstance(raw, (list, tuple)) or len(raw) != len(structure.species):
        return None
    try:
        spins = np.asarray([float(value) for value in raw], dtype=float)
    except (TypeError, ValueError):
        return None
    magnetic = structure.properties.get("magnetic_structure")
    if isinstance(magnetic, dict) and not magnetic_moments_are_collinear(magnetic):
        return None
    return spins


def _operation_matches_host_spins(
    permutation: Sequence[int],
    host_indices: Sequence[int],
    all_spins: np.ndarray | None,
    *,
    preserve_muon_spin: bool,
    spin_relative_tolerance: float,
) -> bool:
    if all_spins is None or not host_indices:
        return True
    host_idx = np.asarray(host_indices, dtype=int)
    host_spins = all_spins[host_idx]
    if not has_nonzero_spins(host_spins.tolist()):
        return True
    mapped_indices = np.asarray([permutation[int(index)] for index in host_idx], dtype=int)
    mapped_spins = all_spins[mapped_indices]
    spin_atol = max(1e-6, float(spin_relative_tolerance) * float(np.max(np.abs(host_spins))))
    if bool(np.allclose(mapped_spins, host_spins, rtol=0.0, atol=spin_atol)):
        return True
    if not preserve_muon_spin and bool(
        np.allclose(mapped_spins, -host_spins, rtol=0.0, atol=spin_atol)
    ):
        return True
    return False


def _same_operation_mod_lattice(
    left: tuple[np.ndarray, np.ndarray],
    right: tuple[np.ndarray, np.ndarray],
    *,
    tol: float = 1e-6,
) -> bool:
    if not np.allclose(left[0], right[0], atol=tol):
        return False
    delta = left[1] - right[1]
    return bool(np.all(np.abs(delta - np.rint(delta)) <= tol))


def _close_operation_group(
    operations: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Close ``operations`` under composition and inversion modulo integer lattice shifts."""

    group: list[tuple[np.ndarray, np.ndarray]] = [
        (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    ]

    def add_if_new(rotation: np.ndarray, translation: np.ndarray) -> bool:
        rot_clean = (
            np.rint(rotation).astype(float)
            if np.allclose(rotation, np.rint(rotation), atol=1e-6)
            else np.asarray(rotation, dtype=float)
        )
        trans_clean = np.asarray(_wrap_fractional_clean(translation), dtype=float)
        candidate = (rot_clean, trans_clean)
        for existing in group:
            if _same_operation_mod_lattice(existing, candidate):
                return False
        if len(group) >= _GROUP_CLOSURE_MAX_ORDER:
            raise ValueError(
                "Symmetry operations did not close into a finite crystallographic group."
            )
        group.append(candidate)
        return True

    for rotation, translation in operations:
        add_if_new(rotation, translation)

    index = 0
    while index < len(group):
        rot_a, trans_a = group[index]
        rot_inv = np.linalg.inv(rot_a)
        add_if_new(rot_inv, -(rot_inv @ trans_a))
        current_len = len(group)
        for other in range(current_len):
            rot_b, trans_b = group[other]
            add_if_new(rot_a @ rot_b, rot_a @ trans_b + trans_a)
            add_if_new(rot_b @ rot_a, rot_b @ trans_a + trans_b)
        index += 1

    return group


def filter_spin_preserving_operations(
    structure: Structure,
    operations: SymmetryOperations | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    preserve_muon_spin: bool = False,
    spin_relative_tolerance: float = _DEFAULT_SPIN_RELATIVE_TOLERANCE,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Return the subset of ``operations`` compatible with ``structure``'s host and muon spins.

    When the host carries collinear magnetic moments in ``properties["atomic_spins"]``,
    operations that preserve the host spin pattern are always kept, and global
    spin-flipping operations are kept only when ``preserve_muon_spin`` is ``False``.
    When ``structure`` contains a single muon, operations with no fixed-point locus
    (glides, screws, non-trivial pure translations) are excluded.
    """

    lattice = lattice_matrix(structure.lattice_vectors)
    positions = np.asarray(structure.fractional_positions, dtype=float).reshape(-1, 3)
    species_keys = _species_match_keys(structure.species)
    muon_indices = [index for index, key in enumerate(species_keys) if key == "__muon__"]
    host_indices = [index for index, key in enumerate(species_keys) if key != "__muon__"]
    spins = _collinear_structure_spins(structure)

    kept: list[tuple[np.ndarray, np.ndarray]] = []
    for rotation, translation in _normalize_operations(operations):
        if len(muon_indices) == 1:
            if (
                project_to_symmetry_locus(
                    positions[muon_indices[0]], [(rotation, translation)], lattice
                )
                is None
            ):
                continue
        permutation = _pair_atoms_under_operation(
            positions, species_keys, rotation, translation, lattice
        )
        if not _operation_matches_host_spins(
            permutation,
            host_indices,
            spins,
            preserve_muon_spin=preserve_muon_spin,
            spin_relative_tolerance=spin_relative_tolerance,
        ):
            continue
        kept.append((rotation, translation))
    return tuple(kept)


def symmetrize_structure_to_operations(
    structure: Structure,
    operations: SymmetryOperations | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    preserve_muon_spin: bool = False,
    spin_relative_tolerance: float = _DEFAULT_SPIN_RELATIVE_TOLERANCE,
) -> Structure:
    """Symmetrize ``structure`` by orbit-averaging same-species partners under ``operations``.

    Each host atom is averaged with its symmetry partners modulo lattice translations
    rather than projected onto the muon's mirror or rotation axis. Stabiliser
    operations are filtered to preserve collinear host magnetic moments (when present),
    excluding global spin-flipping operations when ``preserve_muon_spin=True``.
    """

    lattice = lattice_matrix(structure.lattice_vectors)
    positions = np.asarray(structure.fractional_positions, dtype=float).reshape(-1, 3)
    species_keys = _species_match_keys(structure.species)
    muon_indices = [index for index, key in enumerate(species_keys) if key == "__muon__"]
    host_indices = [index for index, key in enumerate(species_keys) if key != "__muon__"]
    spins = _collinear_structure_spins(structure)

    filtered = filter_spin_preserving_operations(
        structure,
        operations,
        preserve_muon_spin=preserve_muon_spin,
        spin_relative_tolerance=spin_relative_tolerance,
    )
    group = _close_operation_group(filtered)
    if len(muon_indices) == 1 and len(group) > 1:
        if project_to_symmetry_locus(positions[muon_indices[0]], group, lattice) is None:
            raise ValueError(
                "The filtered symmetry operations do not share a common fixed-point locus for the muon."
            )

    # Re-filter closed group against spin constraints to guard against numerical drift.
    permutations: list[list[int]] = []
    valid_group: list[tuple[np.ndarray, np.ndarray]] = []
    for rotation, translation in group:
        permutation = _pair_atoms_under_operation(
            positions, species_keys, rotation, translation, lattice
        )
        if not _operation_matches_host_spins(
            permutation,
            host_indices,
            spins,
            preserve_muon_spin=preserve_muon_spin,
            spin_relative_tolerance=spin_relative_tolerance,
        ):
            continue
        valid_group.append((rotation, translation))
        permutations.append(permutation)

    if len(valid_group) <= 1:
        return Structure(
            label=structure.label,
            origin=structure.origin,
            lattice_vectors=[list(row) for row in structure.lattice_vectors],
            species=list(structure.species),
            fractional_positions=[list(row) for row in structure.fractional_positions],
            source_file=structure.source_file,
            parent_structure_id=structure.parent_structure_id,
            properties=copy.deepcopy(dict(structure.properties)),
        )

    # Verify the atom permutations form a valid group action.
    for idx_a, (rot_a, trans_a) in enumerate(valid_group):
        for idx_b, (rot_b, trans_b) in enumerate(valid_group):
            product = (rot_a @ rot_b, rot_a @ trans_b + trans_a)
            product_idx = next(
                (
                    idx_c
                    for idx_c, op_c in enumerate(valid_group)
                    if _same_operation_mod_lattice(op_c, product)
                ),
                None,
            )
            if product_idx is None:
                continue
            perm_a = permutations[idx_a]
            perm_b = permutations[idx_b]
            perm_ab = permutations[product_idx]
            if any(perm_a[perm_b[atom]] != perm_ab[atom] for atom in range(len(positions))):
                raise ValueError(
                    "Structure atoms are too distorted to form a consistent symmetry orbit mapping."
                )

    n_atoms = len(positions)
    visited = [False] * n_atoms
    new_positions = np.zeros_like(positions)

    for seed in range(n_atoms):
        if visited[seed]:
            continue
        orbit_members = sorted({perm[seed] for perm in permutations})
        for member in orbit_members:
            visited[member] = True

        representative = orbit_members[0]
        if len(orbit_members) == 1 and representative in muon_indices:
            locus = project_to_symmetry_locus(positions[representative], valid_group, lattice)
            if locus is None:
                raise ValueError("Could not project the muon onto the stabiliser symmetry locus.")
            new_positions[representative] = np.asarray(locus.fractional_position, dtype=float)
            continue

        ref_pos = positions[representative]
        deltas = np.empty((len(valid_group), 3), dtype=float)
        for op_idx, (rotation, translation) in enumerate(valid_group):
            partner = permutations[op_idx][representative]
            pulled_back = np.linalg.solve(rotation, positions[partner] - translation)
            deltas[op_idx] = nearest_image_delta(pulled_back, ref_pos, lattice)
        averaged = ref_pos + np.mean(deltas, axis=0)

        stabiliser_ops = [
            valid_group[op_idx]
            for op_idx, perm in enumerate(permutations)
            if perm[representative] == representative
        ]
        if len(stabiliser_ops) > 1:
            rep_locus = project_to_symmetry_locus(averaged, stabiliser_ops, lattice)
            if rep_locus is not None:
                averaged = np.asarray(rep_locus.fractional_position, dtype=float)
        averaged = np.asarray(_wrap_fractional_clean(averaged), dtype=float)

        for member in orbit_members:
            op_idx = next(
                index for index, perm in enumerate(permutations) if perm[representative] == member
            )
            rotation, translation = valid_group[op_idx]
            image = rotation @ averaged + translation
            new_positions[member] = np.asarray(_wrap_fractional_clean(image), dtype=float)

    return Structure(
        label=structure.label,
        origin=structure.origin,
        lattice_vectors=[list(row) for row in structure.lattice_vectors],
        species=list(structure.species),
        fractional_positions=[
            [float(component) for component in row] for row in new_positions.tolist()
        ],
        source_file=structure.source_file,
        parent_structure_id=structure.parent_structure_id,
        properties=copy.deepcopy(dict(structure.properties)),
    )
