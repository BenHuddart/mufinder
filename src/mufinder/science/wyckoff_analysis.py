"""Wyckoff-site assignment helpers for relaxed muon clusters."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import copy
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from mufinder.domain.magnetic_properties import (
    collinear_spins_from_structure,
    has_nonzero_spins,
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
    reduced_lattice,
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


def _conventional_wyckoff_multiplicity(dataset: object, atom_index: int) -> int:
    """Return the Wyckoff multiplicity of ``atom_index`` in spglib's standardized conventional cell."""

    equiv = np.asarray(dataset.equivalent_atoms, dtype=int)  # type: ignore[attr-defined]
    target_class = int(equiv[atom_index])
    std_map = getattr(dataset, "std_mapping_to_primitive", None)
    map_to_prim = getattr(dataset, "mapping_to_primitive", None)
    if std_map is not None and map_to_prim is not None:
        prim_arr = np.asarray(map_to_prim, dtype=int)
        std_arr = np.asarray(std_map, dtype=int)
        prim_indices = np.unique(prim_arr[equiv == target_class])
        count = int(np.count_nonzero(np.isin(std_arr, prim_indices)))
        if count > 0:
            return count
    return int(np.count_nonzero(equiv == target_class))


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
    multiplicity = _conventional_wyckoff_multiplicity(dataset, offset)
    site_symbols = [str(value) for value in dataset.site_symmetry_symbols[offset:]]
    site_symbol = site_symbols[0] if site_symbols else None
    return _CandidateLabel(
        label=f"{multiplicity}{letter}",
        multiplicity=multiplicity,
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


def _single_operation_branches_reduced(
    point_red: np.ndarray,
    r_point: np.ndarray,
    rotation_red: np.ndarray,
    translation_red: np.ndarray,
    inv_lattice_red_t: np.ndarray,
    inv_gram_red: np.ndarray,
    gram_diag_red: np.ndarray,
    *,
    residual_tolerance: float,
) -> tuple[int, list[np.ndarray]] | None:
    """Return ``(rank, valid_shifts_red)`` for one non-identity operation in a reduced basis.

    For any periodic fixed-point locus ``L = L + Z^3``, the Cartesian-nearest fixed
    point to ``point_red`` differs from ``point_red`` by a displacement ``v`` inside
    the Voronoi cell of the reduced lattice, satisfying ``|(G v)_j| <= 0.5 G_{jj}``.
    Searching every integer shift ``n_red`` inside the resulting Voronoi-bounded box
    around ``R_red p_red + t_red - p_red`` guarantees finding the true nearest branch
    even on strongly sheared input cells, while rejecting inconsistent zero rows and
    glide/screw operations.
    """

    matrix = rotation_red - np.eye(3)
    zero_rows = np.linalg.norm(matrix, axis=-1) <= _ZERO_ROW_NORM_TOLERANCE
    for index in np.flatnonzero(zero_rows):
        if (
            abs(float(translation_red[index]) - round(float(translation_red[index])))
            > _ZERO_ROW_RHS_TOLERANCE
        ):
            return None

    m_cart = matrix @ inv_lattice_red_t
    u, singular_values, vt = np.linalg.svd(m_cart, full_matrices=True)
    cutoff = max(1e-10, 1e-10 * float(singular_values[0])) if singular_values.size else 1e-10
    rank = int(np.count_nonzero(singular_values > cutoff))
    if rank == 0:
        return (0, [])

    u_r = u[:, :rank]
    s_r = singular_values[:rank]
    vt_r = vt[:rank, :]

    center_shift = rotation_red @ point_red + translation_red - point_red
    voronoi_bounds = 0.5 * np.sum(
        np.abs(matrix @ inv_gram_red) * gram_diag_red[None, :],
        axis=1,
    )
    axis_values: list[np.ndarray] = []
    for axis in range(3):
        if zero_rows[axis]:
            axis_values.append(np.array([float(round(float(translation_red[axis])))], dtype=float))
            continue
        half_span = max(1.0, float(voronoi_bounds[axis]))
        lo = math.ceil(float(center_shift[axis]) - half_span - 1e-6)
        hi = math.floor(float(center_shift[axis]) + half_span + 1e-6)
        center_int = int(round(float(center_shift[axis])))
        lo = min(lo, center_int)
        hi = max(hi, center_int)
        axis_values.append(np.arange(lo, hi + 1, dtype=float))

    mesh = np.meshgrid(*axis_values, indexing="ij")
    shifts = np.stack([grid.ravel() for grid in mesh], axis=-1)
    if shifts.size == 0:
        return None

    rhs = shifts - translation_red[None, :]
    misfit = (m_cart @ r_point)[None, :] - rhs
    r_proj = r_point[None, :] - (((misfit @ u_r) / s_r[None, :]) @ vt_r)
    residuals = np.linalg.norm((r_proj @ m_cart.T) - rhs, axis=1)
    valid_indices = np.flatnonzero(np.isfinite(residuals) & (residuals <= residual_tolerance))
    if valid_indices.size == 0:
        return None
    return (rank, [np.asarray(shifts[int(index)], dtype=float) for index in valid_indices])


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

    Reduces ``lattice_vectors`` via :func:`~mufinder.science.lattice.reduced_lattice`
    and searches every periodic shift branch within the Voronoi-cell metric bound
    for each operation, rejects inconsistent zero-row and glide/screw branches,
    and computes the minimum-distance projection plus orthonormal tangent and
    normal bases in the actual Cartesian metric of ``lattice_vectors``.
    Returns ``None`` when ``operations`` have no common fixed-point locus.
    """

    point = np.asarray(reference_fractional, dtype=float).reshape(3)
    lattice = lattice_matrix(lattice_vectors)
    inv_lattice = np.linalg.inv(lattice)
    reduced_lat, transform = reduced_lattice(lattice)
    transform_f = np.asarray(transform, dtype=float)
    inv_transform_f = np.rint(np.linalg.inv(transform_f)).astype(float)
    inv_reduced_lat = np.linalg.inv(reduced_lat)
    inv_reduced_lat_t = inv_reduced_lat.T
    gram_red = reduced_lat @ reduced_lat.T
    inv_gram_red = np.linalg.inv(gram_red)
    gram_diag_red = np.diag(gram_red)

    normalized = _normalize_operations(operations)
    point_red = point @ inv_transform_f
    r_point = point @ lattice

    non_identity: list[tuple[np.ndarray, np.ndarray, int, list[np.ndarray]]] = []
    identity = np.eye(3)
    for rotation, translation in normalized:
        if np.allclose(rotation, identity, atol=_ZERO_ROW_NORM_TOLERANCE):
            if np.any(np.abs(translation - np.round(translation)) > _ZERO_ROW_RHS_TOLERANCE):
                return None
            continue
        orig_matrix = rotation - identity
        orig_zero_rows = np.linalg.norm(orig_matrix, axis=-1) <= _ZERO_ROW_NORM_TOLERANCE
        for index in np.flatnonzero(orig_zero_rows):
            if (
                abs(float(translation[index]) - round(float(translation[index])))
                > _ZERO_ROW_RHS_TOLERANCE
            ):
                return None

        rot_red_raw = inv_transform_f.T @ rotation @ transform_f.T
        rot_red = (
            np.rint(rot_red_raw)
            if np.allclose(rotation, np.rint(rotation), atol=1e-9)
            else rot_red_raw
        )
        trans_red = inv_transform_f.T @ translation
        branch_info = _single_operation_branches_reduced(
            point_red,
            r_point,
            rot_red,
            trans_red,
            inv_reduced_lat_t,
            inv_gram_red,
            gram_diag_red,
            residual_tolerance=residual_tolerance,
        )
        if branch_info is None:
            return None
        rank, valid_shifts = branch_info
        if rank > 0:
            non_identity.append((rot_red, trans_red, rank, valid_shifts))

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

    for rotation_red, translation_red, _op_rank, valid_shifts in non_identity:
        matrix = rotation_red - identity
        zero_rows = np.linalg.norm(matrix, axis=-1) <= _ZERO_ROW_NORM_TOLERANCE
        m_cart = matrix @ inv_reduced_lat_t
        candidate_a = np.vstack([a_cart, m_cart]) if a_cart.size else m_cart
        u, singular_values, vt = np.linalg.svd(candidate_a, full_matrices=True)
        cutoff = max(1e-10, 1e-10 * float(singular_values[0])) if singular_values.size else 1e-10
        new_rank = int(np.count_nonzero(singular_values > cutoff))

        if new_rank == current_rank:
            kept: list[tuple[np.ndarray, np.ndarray]] = []
            for b_vec, r_proj in subspaces:
                f_proj_red = r_proj @ inv_reduced_lat
                n_check = np.round(rotation_red @ f_proj_red + translation_red - f_proj_red)
                if np.any(
                    zero_rows & (np.abs(n_check - translation_red) > _ZERO_ROW_RHS_TOLERANCE)
                ):
                    continue
                frac_err = rotation_red @ f_proj_red + translation_red - f_proj_red - n_check
                cart_err = float(np.linalg.norm(frac_err @ reduced_lat))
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
            f_proj_red = r_proj @ inv_reduced_lat
            shift_candidates = list(valid_shifts)
            local_n = np.round(rotation_red @ f_proj_red + translation_red - f_proj_red)
            if not np.any(
                zero_rows & (np.abs(local_n - translation_red) > _ZERO_ROW_RHS_TOLERANCE)
            ):
                if not any(
                    np.allclose(local_n, existing, atol=1e-9) for existing in shift_candidates
                ):
                    shift_candidates.append(local_n)
            for shift in shift_candidates:
                new_b = (
                    np.concatenate([b_vec, shift - translation_red])
                    if b_vec.size
                    else (shift - translation_red)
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
        f_proj_red = r_proj @ inv_reduced_lat
        ok = True
        for rotation_red, translation_red, _, _ in non_identity:
            image = rotation_red @ f_proj_red + translation_red
            n_check = np.round(image - f_proj_red)
            if float(np.linalg.norm((image - f_proj_red - n_check) @ reduced_lat)) > max(
                residual_tolerance, 1e-6
            ):
                ok = False
                break
        if not ok:
            continue
        distance = float(np.linalg.norm(r_proj - r_point))
        wrapped = _wrap_fractional_clean(r_proj @ inv_lattice)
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

    orbit_tol = max(float(symprec), 1e-12)
    orbit = _as_tuples(
        symmetry_orbit(position, operations, lattice_vectors=lattice, tolerance=orbit_tol)
    )
    if not orbit:
        return _unavailable_match("Could not construct a symmetry orbit for the position.")

    host_distances = (
        nearest_image_distance_matrix([position], host_positions, lattice)[0]
        if len(host_positions)
        else np.empty((0,), dtype=float)
    )
    min_host_distance = float(np.min(host_distances)) if host_distances.size else float("inf")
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
            <= orbit_tol
        )
    )
    special = stabilizer > 1 or len(orbit) < symmetry_count

    host_dataset = get_crystal_symmetry_dataset(host_cell, symprec=float(symprec))
    # Try labelling the query's own orbit whenever it is outside spglib's overlap tolerance;
    # occupancy only toggles the ``occupied`` flag and never suppresses a resolvable Wyckoff
    # label. Reserve the host-atom fallback for an actual overlap with a host site.
    label = (
        _label_candidate(host_cell, orbit, symprec=float(symprec))
        if min_host_distance > orbit_tol
        else None
    )
    if (
        label is not None
        and host_dataset is not None
        and label.space_group_number != int(host_dataset.number)
    ):
        label = None
    if label is not None:
        special = (len(orbit) < symmetry_count) or (
            label.site_symmetry_symbol not in (None, "", "1")
        )
    if label is None and host_dataset is not None and len(host_positions):
        if min_host_distance <= max(orbit_tol * 2.0, float(occupancy_tolerance_ang)):
            nearest_index = int(np.argmin(host_distances))
            host_multiplicity = _conventional_wyckoff_multiplicity(host_dataset, nearest_index)
            host_cell_orbit_size = int(
                np.count_nonzero(
                    host_dataset.equivalent_atoms == host_dataset.equivalent_atoms[nearest_index]
                )
            )
            letter = str(host_dataset.wyckoffs[nearest_index])
            site_symbols = host_dataset.site_symmetry_symbols
            site_symbol = (
                str(site_symbols[nearest_index]) if nearest_index < len(site_symbols) else None
            )
            special = (site_symbol not in (None, "", "1")) or (
                host_cell_orbit_size < symmetry_count
            )
            label = _CandidateLabel(
                label=f"{host_multiplicity}{letter}",
                multiplicity=host_multiplicity,
                letter=letter,
                site_symmetry_symbol=site_symbol,
                space_group_number=int(host_dataset.number),
                space_group_symbol=str(host_dataset.international),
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
    """Return canonical full CASTEP species keys preserving sub-species labels (e.g. ``Fe:A``)."""

    keys: list[str] = []
    for label in species:
        if is_muon_label(label):
            keys.append("__muon__")
        else:
            text = str(label).strip()
            if ":" in text:
                head, tail = text.split(":", 1)
                element = species_element_symbol(head)
                prefix = element.casefold() if element is not None else head.strip().casefold()
                keys.append(f"{prefix}:{tail.strip().casefold()}")
            else:
                element = species_element_symbol(text)
                keys.append(
                    element.casefold()
                    if element is not None and text.casefold() == element.casefold()
                    else text.casefold()
                )
    return keys


def _operation_preserves_species_pairing(
    positions: np.ndarray,
    species_keys: Sequence[str],
    host_indices: Sequence[int],
    permutation: Sequence[int],
    rotation: np.ndarray,
    translation: np.ndarray,
    lattice: np.ndarray,
    *,
    tol_ang: float = 1e-6,
) -> bool:
    """Return whether no host atom maps strictly closer to a different species than its partner."""

    if len(host_indices) <= 1:
        return True
    host_idx = np.asarray(host_indices, dtype=int)
    if len({species_keys[int(index)] for index in host_idx}) <= 1:
        return True
    host_positions = positions[host_idx]
    mapped_host = host_positions @ rotation.T + translation
    dist_matrix = nearest_image_distance_matrix(mapped_host, host_positions, lattice)
    pos_in_host = {int(atom_idx): local_idx for local_idx, atom_idx in enumerate(host_idx)}
    for local_i, atom_i in enumerate(host_idx):
        partner = permutation[int(atom_i)]
        local_partner = pos_in_host.get(partner)
        if local_partner is None:
            return False
        assigned_dist = float(dist_matrix[local_i, local_partner])
        min_any_dist = float(np.min(dist_matrix[local_i]))
        if assigned_dist > min_any_dist + tol_ang:
            return False
    return True


def _pair_atoms_under_operation(
    positions: np.ndarray,
    species_keys: Sequence[str],
    rotation: np.ndarray,
    translation: np.ndarray,
    lattice: np.ndarray,
) -> list[int]:
    """Return bijection ``perm`` mapping atom ``i`` to same-species atom near ``R f_i + t``."""

    from scipy.optimize import linear_sum_assignment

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
    """Return collinear per-atom spins using MuFinder's shared magnetic-property reader."""

    spins = collinear_spins_from_structure(structure)
    return None if spins is None else np.asarray(spins, dtype=float)


def _operation_spin_discrepancy(
    permutation: Sequence[int],
    host_indices: Sequence[int],
    all_spins: np.ndarray | None,
    *,
    preserve_muon_spin: bool,
    spin_relative_tolerance: float,
) -> float | None:
    """Return the host spin discrepancy if ``permutation`` matches within tolerance, else ``None``."""

    if all_spins is None or not host_indices:
        return 0.0
    host_idx = np.asarray(host_indices, dtype=int)
    host_spins = all_spins[host_idx]
    if not has_nonzero_spins(host_spins.tolist()):
        return 0.0
    mapped_indices = np.asarray([permutation[int(index)] for index in host_idx], dtype=int)
    mapped_spins = all_spins[mapped_indices]
    spin_atol = max(1e-6, float(spin_relative_tolerance) * float(np.max(np.abs(host_spins))))
    same_err = float(np.max(np.abs(mapped_spins - host_spins)))
    best_err: float | None = same_err if same_err <= spin_atol else None
    if not preserve_muon_spin:
        flip_err = float(np.max(np.abs(mapped_spins + host_spins)))
        if flip_err <= spin_atol and (best_err is None or flip_err < best_err):
            best_err = flip_err
    return best_err


def _operation_matches_host_spins(
    permutation: Sequence[int],
    host_indices: Sequence[int],
    all_spins: np.ndarray | None,
    *,
    preserve_muon_spin: bool,
    spin_relative_tolerance: float,
) -> bool:
    return (
        _operation_spin_discrepancy(
            permutation,
            host_indices,
            all_spins,
            preserve_muon_spin=preserve_muon_spin,
            spin_relative_tolerance=spin_relative_tolerance,
        )
        is not None
    )


def _prune_to_closed_subgroup(
    entries: Sequence[tuple[tuple[np.ndarray, np.ndarray], list[int], float]],
) -> list[tuple[tuple[np.ndarray, np.ndarray], list[int]]]:
    """Prune tolerance-filtered operations to a closed subgroup containing the identity."""

    identity = (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    active = list(entries)

    while len(active) > 1:
        # ``active`` changes only between passes, so one lookup serves a pass.
        lookup = _OperationLookup(op for op, _perm, _err in active)
        # 1. Remove any element whose inverse is absent from the retained set.
        dropped_inverse = False
        next_active: list[tuple[tuple[np.ndarray, np.ndarray], list[int], float]] = []
        for op, perm, err in active:
            if _same_operation_mod_lattice(op, identity):
                next_active.append((op, perm, err))
                continue
            rot_inv = np.linalg.inv(op[0])
            inv_op = (rot_inv, -(rot_inv @ op[1]))
            if lookup.find(inv_op) is not None:
                next_active.append((op, perm, err))
            else:
                dropped_inverse = True
        if dropped_inverse:
            active = next_active
            continue

        # 2. Find any pair (a, b) whose product is missing; drop the higher-discrepancy factor.
        missing_pair: tuple[int, int] | None = None
        for idx_a, (op_a, _perm_a, _err_a) in enumerate(active):
            for idx_b, (op_b, _perm_b, _err_b) in enumerate(active):
                product = (op_a[0] @ op_b[0], op_a[0] @ op_b[1] + op_a[1])
                if lookup.find(product) is None:
                    missing_pair = (idx_a, idx_b)
                    break
            if missing_pair is not None:
                break
        if missing_pair is None:
            break

        idx_a, idx_b = missing_pair
        # Never drop the identity; prefer dropping the element with larger spin discrepancy.
        if _same_operation_mod_lattice(active[idx_a][0], identity):
            drop_idx = idx_b
        elif _same_operation_mod_lattice(active[idx_b][0], identity):
            drop_idx = idx_a
        elif active[idx_a][2] > active[idx_b][2] + 1e-12:
            drop_idx = idx_a
        elif active[idx_b][2] > active[idx_a][2] + 1e-12:
            drop_idx = idx_b
        else:
            drop_idx = max(idx_a, idx_b)
        active.pop(drop_idx)

    return [(op, perm) for op, perm, _err in active]


def _same_operation_mod_lattice(
    left: tuple[np.ndarray, np.ndarray],
    right: tuple[np.ndarray, np.ndarray],
    *,
    tol: float = 1e-6,
) -> bool:
    if not _entries_close(left[0], right[0], tol):
        return False
    delta = np.asarray(left[1], dtype=float) - np.asarray(right[1], dtype=float)
    return bool((np.abs(delta - np.rint(delta)) <= tol).all())


def _entries_close(left: np.ndarray, right: np.ndarray, atol: float) -> bool:
    """``np.allclose(left, right, atol=atol)`` with its default ``rtol``, without its overhead.

    Each entry passes when ``|left - right| <= atol + 1e-5 * |right|``, the test
    ``np.allclose`` makes for finite ``right``. ``np.allclose`` also treats equal
    infinities as close and never an infinite ``right`` otherwise, so when ``right``
    has a non-finite entry it decides.
    """

    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    bound = atol + 1e-5 * np.abs(right_values)
    if not np.isfinite(bound).all():
        return bool(np.allclose(left_values, right_values, atol=atol))
    return bool((np.abs(left_values - right_values) <= bound).all())


def _rotation_key(rotation: np.ndarray) -> bytes | None:
    """The integer matrix nearest ``rotation``, or ``None`` when it is not near one.

    ``_same_operation_mod_lattice`` calls two rotations equal when every entry passes
    ``|left - right| <= 1e-6 + 1e-5 * |right|`` (see ``_entries_close``); the target is
    ``right``. Two matrices within 0.25 of integer matrices with entries up to 1e4 that
    pass it round to the same integers, since 0.25 + 0.25 + 1e-6 + 1e-5 * (1e4 + 0.25) < 1;
    so operations with different keys are never equal. A matrix with a non-finite entry
    has no key.
    """

    matrix = np.asarray(rotation, dtype=float)
    if not np.isfinite(matrix).all():
        return None
    rounded = np.rint(matrix)
    if not (np.all(np.abs(matrix - rounded) <= 0.25) and np.all(np.abs(rounded) <= 1e4)):
        return None
    return rounded.astype(np.int64).tobytes()


class _OperationLookup:
    """Operations found modulo lattice translations without comparing every one.

    ``find`` returns what scanning the operations in order with
    ``_same_operation_mod_lattice`` returns, the first equal one or ``None``, but
    compares only those whose rotation has the target's key (see ``_rotation_key``)
    and those without a key. A target without a key is compared with every operation.
    """

    def __init__(self, operations: Iterable[tuple[np.ndarray, np.ndarray]] = ()) -> None:
        self._operations: list[tuple[np.ndarray, np.ndarray]] = []
        self._by_rotation: dict[bytes, list[int]] = {}
        self._unkeyed: list[int] = []
        for operation in operations:
            self.add(operation)

    def add(self, operation: tuple[np.ndarray, np.ndarray]) -> None:
        index = len(self._operations)
        self._operations.append(operation)
        key = _rotation_key(operation[0])
        if key is None:
            self._unkeyed.append(index)
        else:
            self._by_rotation.setdefault(key, []).append(index)

    def find(self, target: tuple[np.ndarray, np.ndarray]) -> int | None:
        key = _rotation_key(target[0])
        candidates: Iterable[int]
        if key is None:
            candidates = range(len(self._operations))
        elif self._unkeyed:
            candidates = sorted((*self._by_rotation.get(key, ()), *self._unkeyed))
        else:
            candidates = self._by_rotation.get(key, ())
        return next(
            (
                index
                for index in candidates
                if _same_operation_mod_lattice(self._operations[index], target)
            ),
            None,
        )


def _close_operation_group(
    operations: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Close ``operations`` under composition and inversion modulo integer lattice shifts."""

    group: list[tuple[np.ndarray, np.ndarray]] = [
        (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    ]
    lookup = _OperationLookup(group)

    def add_if_new(rotation: np.ndarray, translation: np.ndarray) -> bool:
        rot_clean = (
            np.rint(rotation).astype(float)
            if _entries_close(rotation, np.rint(rotation), 1e-6)
            else np.asarray(rotation, dtype=float)
        )
        trans_clean = np.asarray(_wrap_fractional_clean(translation), dtype=float)
        candidate = (rot_clean, trans_clean)
        if lookup.find(candidate) is not None:
            return False
        if len(group) >= _GROUP_CLOSURE_MAX_ORDER:
            raise ValueError(
                "Symmetry operations did not close into a finite crystallographic group."
            )
        group.append(candidate)
        lookup.add(candidate)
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

    When the host carries collinear magnetic moments (via ``atomic_spins``,
    ``initial_magnetic_moments``, or a collinear ``magnetic_structure``),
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
        if not _operation_preserves_species_pairing(
            positions,
            species_keys,
            host_indices,
            permutation,
            rotation,
            translation,
            lattice,
        ):
            continue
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


def _closed_spin_preserving_entries(
    structure: Structure,
    operations: SymmetryOperations | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    preserve_muon_spin: bool = False,
    spin_relative_tolerance: float = _DEFAULT_SPIN_RELATIVE_TOLERANCE,
    require_common_muon_locus: bool = False,
) -> list[tuple[tuple[np.ndarray, np.ndarray], list[int]]]:
    """Filter, close, and prune ``operations`` to the closed subgroup preserved by ``structure``."""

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
    if require_common_muon_locus and len(muon_indices) == 1 and len(group) > 1:
        if project_to_symmetry_locus(positions[muon_indices[0]], group, lattice) is None:
            raise ValueError(
                "The filtered symmetry operations do not share a common fixed-point locus for the muon."
            )

    spin_filtered: list[tuple[tuple[np.ndarray, np.ndarray], list[int], float]] = []
    for rotation, translation in group:
        permutation = _pair_atoms_under_operation(
            positions, species_keys, rotation, translation, lattice
        )
        if not _operation_preserves_species_pairing(
            positions,
            species_keys,
            host_indices,
            permutation,
            rotation,
            translation,
            lattice,
        ):
            continue
        spin_error = _operation_spin_discrepancy(
            permutation,
            host_indices,
            spins,
            preserve_muon_spin=preserve_muon_spin,
            spin_relative_tolerance=spin_relative_tolerance,
        )
        if spin_error is None:
            continue
        spin_filtered.append(((rotation, translation), permutation, spin_error))

    return _prune_to_closed_subgroup(spin_filtered)


def closed_spin_preserving_subgroup(
    structure: Structure,
    operations: SymmetryOperations | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    preserve_muon_spin: bool = False,
    spin_relative_tolerance: float = _DEFAULT_SPIN_RELATIVE_TOLERANCE,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Return the exact closed subgroup of ``operations`` preserved by ``structure``.

    Applies :func:`filter_spin_preserving_operations`, closes the candidate
    group, enforces species-label pairing and collinear host-spin tolerances,
    and prunes to a closed subgroup containing the identity — matching the
    exact group used by :func:`symmetrize_structure_to_operations`.
    """

    entries = _closed_spin_preserving_entries(
        structure,
        operations,
        preserve_muon_spin=preserve_muon_spin,
        spin_relative_tolerance=spin_relative_tolerance,
        require_common_muon_locus=False,
    )
    return tuple(op for op, _perm in entries)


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

    closed_entries = _closed_spin_preserving_entries(
        structure,
        operations,
        preserve_muon_spin=preserve_muon_spin,
        spin_relative_tolerance=spin_relative_tolerance,
        require_common_muon_locus=True,
    )
    valid_group = [op for op, _perm in closed_entries]
    permutations = [perm for _op, perm in closed_entries]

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

    # Verify the closed subgroup's atom permutations form a valid group action.
    lookup = _OperationLookup(valid_group)
    for idx_a, (rot_a, trans_a) in enumerate(valid_group):
        for idx_b, (rot_b, trans_b) in enumerate(valid_group):
            product = (rot_a @ rot_b, rot_a @ trans_b + trans_a)
            product_idx = lookup.find(product)
            if product_idx is None:
                raise ValueError("Retained symmetry operations do not form a closed group.")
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
