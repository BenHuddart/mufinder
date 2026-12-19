"""Helpers for Monkhorst-Pack grid generation from reciprocal-space spacing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

from mufinder.domain.text import grid_text


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return (float(a[0]) * float(b[0])) + (float(a[1]) * float(b[1])) + (float(a[2]) * float(b[2]))


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        (float(a[1]) * float(b[2])) - (float(a[2]) * float(b[1])),
        (float(a[2]) * float(b[0])) - (float(a[0]) * float(b[2])),
        (float(a[0]) * float(b[1])) - (float(a[1]) * float(b[0])),
    )


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(_dot(v, v))


def reciprocal_lattice_vectors(
    lattice_vectors: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return reciprocal vectors in Å⁻¹ using b_i = 2*pi * (a_j x a_k) / V."""

    if len(lattice_vectors) != 3:
        raise ValueError("lattice_vectors must contain three vectors.")

    a1 = lattice_vectors[0]
    a2 = lattice_vectors[1]
    a3 = lattice_vectors[2]
    if len(a1) != 3 or len(a2) != 3 or len(a3) != 3:
        raise ValueError("Each lattice vector must have three components.")

    v = _dot(a1, _cross(a2, a3))
    if not math.isfinite(v) or abs(v) <= 1e-12:
        raise ValueError("Lattice vectors must define a non-zero cell volume.")

    scale = (2.0 * math.pi) / v
    b1_raw = _cross(a2, a3)
    b2_raw = _cross(a3, a1)
    b3_raw = _cross(a1, a2)

    b1 = tuple(scale * float(component) for component in b1_raw)
    b2 = tuple(scale * float(component) for component in b2_raw)
    b3 = tuple(scale * float(component) for component in b3_raw)
    return b1, b2, b3


def grid_from_spacing(
    lattice_vectors: Sequence[Sequence[float]],
    spacing: float,
) -> tuple[int, int, int]:
    """Return CASTEP-equivalent KPOINT_MP_GRID for a spacing in Å⁻¹.

    CASTEP uses reciprocal-vector magnitudes with:
    ``n_i = floor(|b_i| / (2*pi*spacing)) + 1``
    """

    spacing_value = float(spacing)
    if not math.isfinite(spacing_value) or spacing_value <= 0.0:
        raise ValueError("spacing must be a positive finite value in Å⁻¹.")

    reciprocal = reciprocal_lattice_vectors(lattice_vectors)
    denominator = 2.0 * math.pi * spacing_value

    grid: list[int] = []
    for vector in reciprocal:
        magnitude = _norm(vector)
        # Allow a few binary rounding steps at an exact breakpoint. A fixed
        # tolerance also promotes genuinely coarser spacings in .cell text.
        ratio = magnitude / denominator
        count = math.floor(ratio + 4 * math.ulp(ratio)) + 1
        grid.append(max(1, count))

    return (grid[0], grid[1], grid[2])


def kpoint_count_for_spacing(
    lattice_vectors: Sequence[Sequence[float]],
    spacing: float,
) -> float:
    """Continuous interpolation of CASTEP's spacing -> n_kpoints relation.

    Drops the ``floor`` from :func:`grid_from_spacing` so the mapping is
    smooth, letting us position spacing-labelled tick marks on a convergence
    plot whose primary x-axis is the integer number of k-points. At integer
    grids the continuous value agrees with the discrete CASTEP grid.
    """

    spacing_value = float(spacing)
    if not math.isfinite(spacing_value) or spacing_value <= 0.0:
        raise ValueError("spacing must be a positive finite value in Å⁻¹.")

    reciprocal = reciprocal_lattice_vectors(lattice_vectors)
    denominator = 2.0 * math.pi * spacing_value

    product = 1.0
    for vector in reciprocal:
        magnitude = _norm(vector)
        product *= (magnitude / denominator) + 1.0
    return product


def generate_kpoint_grids(
    lattice_vectors: Sequence[Sequence[float]],
    spacing: float,
) -> tuple[tuple[int, int, int], ...]:
    """Enumerate the distinct CASTEP grids from ``(1,1,1)`` up to the spacing-derived cap.

    Walks CASTEP's spacing trajectory through ``(n_1, n_2, n_3)`` space so that
    every emitted grid is reproducible by some ``KPOINT_MP_SPACING`` via
    :func:`grid_from_spacing`. CASTEP's spacing-to-grid mapping is piecewise
    constant with breakpoints at ``|b_i|/(2*pi*n)`` for axis ``i`` and integer
    ``n``; probing at each breakpoint enumerates every reachable grid between
    ``(1, 1, 1)`` and ``grid_from_spacing(lattice_vectors, spacing)``.
    """

    max_grid = grid_from_spacing(lattice_vectors, spacing)
    reciprocal = reciprocal_lattice_vectors(lattice_vectors)
    magnitudes = tuple(_norm(vector) for vector in reciprocal)
    two_pi = 2.0 * math.pi

    cap = max(max_grid)
    thresholds: set[float] = set()
    for magnitude in magnitudes:
        if magnitude <= 0.0:
            continue
        for index in range(1, cap + 1):
            thresholds.add(magnitude / (two_pi * index))

    grids: list[tuple[int, int, int]] = [(1, 1, 1)]
    seen: set[tuple[int, int, int]] = {(1, 1, 1)}
    for threshold in sorted(thresholds, reverse=True):
        candidate = grid_from_spacing(lattice_vectors, threshold)
        clamped = (
            min(candidate[0], max_grid[0]),
            min(candidate[1], max_grid[1]),
            min(candidate[2], max_grid[2]),
        )
        if clamped not in seen:
            seen.add(clamped)
            grids.append(clamped)
        if clamped == max_grid:
            break

    return tuple(grids)


def kpoint_count(grid: tuple[int, int, int]) -> int:
    return int(grid[0]) * int(grid[1]) * int(grid[2])


#: The most points a Monkhorst-Pack grid may have for
#: :func:`irreducible_kpoint_count`, which keeps one count under a second.
MAX_COUNTED_GRID_POINTS = 250_000

#: The most rotations a crystallographic point group has.
_MAX_POINT_GROUP_ORDER = 48


def irreducible_kpoint_count(
    grid: Sequence[int],
    rotations: Sequence[Sequence[Sequence[float]]] = (),
    *,
    time_reversal: bool = True,
) -> int:
    """Return how many symmetry-distinct points a Monkhorst-Pack grid holds.

    The grid ``(q_1, q_2, q_3)`` has the points ``k_i = (2r - q_i - 1) / (2 q_i)``
    for ``r = 1 … q_i`` in fractional reciprocal coordinates, so an even ``q_i``
    leaves Gamma out. Two points are the same when one maps onto the other,
    modulo a reciprocal lattice vector, under an operation of the group the
    ``rotations`` generate (the identity always included) together with time
    reversal (``k → -k``) when ``time_reversal`` is set. The count is the number
    of orbits that contain at least one grid point; an image that falls between
    grid points still belongs to its orbit.

    ``rotations`` are fractional real-space rotation matrices with integer
    entries, as spglib returns them (``x' = W x``). They act on ``k`` through
    their transpose; over a complete group this gives the same set as the
    inverse transpose, so the count does not depend on that choice. The
    arithmetic is exact: every point is held as an integer over the common
    denominator ``2 · lcm(q_1, q_2, q_3)``.

    Raises ``ValueError`` for a grid count below 1, a grid of more than
    :data:`MAX_COUNTED_GRID_POINTS` points, or a rotation that is not an
    integer matrix with determinant ±1 or generates more than 48 operations.
    """

    counts = tuple(int(value) for value in grid)
    if len(counts) != 3 or any(value < 1 for value in counts):
        raise ValueError("grid must hold three positive integers.")
    if counts[0] * counts[1] * counts[2] > MAX_COUNTED_GRID_POINTS:
        raise ValueError(f"grid has more than {MAX_COUNTED_GRID_POINTS} points.")

    common = math.lcm(*counts)
    denominator = 2 * common
    axes = [
        ((2 * np.arange(1, count + 1) - count - 1) * (common // count)) % denominator
        for count in counts
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.int64)

    smallest: np.ndarray | None = None
    for rotation in _rotation_group(rotations, time_reversal=time_reversal):
        # Row vector times W is W^T applied to k.
        images = (points @ rotation) % denominator
        keys = (images[:, 0] * denominator + images[:, 1]) * denominator + images[:, 2]
        smallest = keys if smallest is None else np.minimum(smallest, keys)
    assert smallest is not None
    return int(np.unique(smallest).size)


def _rotation_group(
    rotations: Sequence[Sequence[Sequence[float]]], *, time_reversal: bool
) -> list[np.ndarray]:
    """Return the group ``rotations`` generate with the identity, and ``-W`` for each with time reversal."""

    generators: list[np.ndarray] = [np.eye(3, dtype=np.int64)]
    for rotation in rotations:
        matrix = np.asarray(rotation, dtype=float)
        rounded = np.rint(matrix)
        if matrix.shape != (3, 3) or not np.allclose(matrix, rounded, atol=1e-6):
            raise ValueError("rotations must be 3 x 3 integer matrices.")
        integer = rounded.astype(np.int64)
        if abs(round(float(np.linalg.det(integer)))) != 1:
            raise ValueError("rotations must have determinant 1 or -1.")
        generators.append(integer)
    if time_reversal:
        generators.append(-np.eye(3, dtype=np.int64))

    group = {matrix.tobytes(): matrix for matrix in generators}
    frontier = list(group.values())
    while frontier:
        found: list[np.ndarray] = []
        for left in frontier:
            for right in generators:
                product = left @ right
                key = product.tobytes()
                if key not in group:
                    group[key] = product
                    found.append(product)
        if len(group) > 2 * _MAX_POINT_GROUP_ORDER:
            raise ValueError("rotations generate more operations than a point group has.")
        frontier = found
    return list(group.values())


def format_kpoint_grid(grid: tuple[int, int, int]) -> str:
    return grid_text(grid)


def most_uniform_grid(
    lattice_vectors: Sequence[Sequence[float]],
    grids: Sequence[tuple[int, int, int]],
) -> tuple[int, int, int]:
    """Return the grid whose per-axis k-point spacings are closest to equal.

    Each axis is sampled at spacing ``|b_i| / (2*pi*n_i)``; the most uniform grid
    has the smallest ratio of its largest to its smallest axis spacing, which is
    the shape ``generate_kpoint_grids`` produces for the cell. Used to choose
    between grids with the same k-point count, which cannot share a point on a
    count-based convergence axis. Ties keep the earlier grid.
    """

    if not grids:
        raise ValueError("At least one grid is required.")
    magnitudes = [_norm(vector) for vector in reciprocal_lattice_vectors(lattice_vectors)]

    def anisotropy(grid: tuple[int, int, int]) -> float:
        spacings = [
            magnitude / (2.0 * math.pi * max(1, int(n)))
            for magnitude, n in zip(magnitudes, grid, strict=True)
        ]
        return max(spacings) / min(spacings)

    best = grids[0]
    best_score = anisotropy(best)
    for grid in grids[1:]:
        score = anisotropy(grid)
        if score < best_score - 1e-12:
            best, best_score = grid, score
    return best


def lattice_matches(
    lhs: Sequence[Sequence[float]],
    rhs: Sequence[Sequence[float]],
    *,
    tol: float = 1e-6,
) -> bool:
    if len(lhs) != 3 or len(rhs) != 3:
        return False

    for lhs_row, rhs_row in zip(lhs, rhs, strict=False):
        if len(lhs_row) != 3 or len(rhs_row) != 3:
            return False
        for lhs_value, rhs_value in zip(lhs_row, rhs_row, strict=False):
            if abs(float(lhs_value) - float(rhs_value)) > tol:
                return False
    return True


def lattice_parameters(
    lattice_vectors: Sequence[Sequence[float]],
) -> tuple[float, float, float, float, float, float]:
    """Return ``(a, b, c, alpha, beta, gamma)`` for a 3x3 lattice.

    Lengths are in Angstrom and angles are in degrees.
    """

    if len(lattice_vectors) != 3:
        raise ValueError("lattice_vectors must contain three vectors.")

    a1 = lattice_vectors[0]
    a2 = lattice_vectors[1]
    a3 = lattice_vectors[2]
    if len(a1) != 3 or len(a2) != 3 or len(a3) != 3:
        raise ValueError("Each lattice vector must have three components.")

    a = _norm(a1)
    b = _norm(a2)
    c = _norm(a3)
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError("Lattice vector lengths must be greater than zero.")

    alpha = _angle_degrees(a2, a3)
    beta = _angle_degrees(a1, a3)
    gamma = _angle_degrees(a1, a2)
    return (a, b, c, alpha, beta, gamma)


def _spacing_bounds(
    lattice_vectors: Sequence[Sequence[float]],
    counts: tuple[int, int, int],
) -> tuple[float, float]:
    """Intersect the three axes' (exclusive lower, inclusive upper] intervals."""

    reciprocal = reciprocal_lattice_vectors(lattice_vectors)
    lengths = [_norm(vector) / math.tau for vector in reciprocal]
    lower = max(b / n for b, n in zip(lengths, counts, strict=True))
    upper = min(b / (n - 1) for b, n in zip(lengths, counts, strict=True) if n > 1)
    return lower, upper


def spacing_from_grid(
    lattice_vectors: Sequence[Sequence[float]],
    grid: tuple[int, int, int],
    *,
    compact: bool = False,
) -> float:
    """Suggest a spacing in Å⁻¹ that survives the editor and .cell writer.

    Prefer the coarsest interior value. For a compact label start at four
    significant figures and add digits only as needed. Raise ValueError for
    Gamma-only sampling or if no safe spacing represents the grid.
    """

    counts = (int(grid[0]), int(grid[1]), int(grid[2]))
    if min(counts) <= 0:
        raise ValueError("grid values must be positive integers.")
    if counts == (1, 1, 1):
        raise ValueError("No spacing represents the (1, 1, 1) Gamma-only grid.")

    # The .cell writer uses 12 significant figures for both LATTICE_CART
    # and KPOINT_MP_SPACING. A rounded vector can move either breakpoint.
    lower, upper = _spacing_bounds(lattice_vectors, counts)
    written = [[float(f"{v:.12g}") for v in row] for row in lattice_vectors]
    written_lower, written_upper = _spacing_bounds(written, counts)
    lower = max(lower, written_lower)
    upper = min(upper, written_upper)

    # Stay clear of binary roundoff at both ends. The parameter editor
    # accepts 12 decimal places, which for s < 0.1 is stricter than .12g.
    lower += 8 * math.ulp(lower)
    upper -= 8 * math.ulp(upper)
    if lower < upper:
        exponent = math.floor(math.log10(upper))
        for digits in range(4 if compact else 12, 13):
            scale = 10.0 ** min(12, digits - 1 - exponent)
            spacing = math.floor(upper * scale) / scale
            if lower < spacing <= upper:
                return spacing
    raise ValueError("No safe spacing represents this grid at the available precision.")


def distinct_grid_spacings(
    lattice_vectors: Sequence[Sequence[float]],
    grids: Mapping[float, tuple[int, int, int]],
) -> dict[float, float]:
    """Return the spacing of each grid on ``lattice_vectors``, keyed like ``grids``.

    The keys are visited in ascending order and the series is strictly
    decreasing: the Gamma-only grid, grids with no spacing, and repeats of the
    previous spacing are left out.
    """

    spacings: dict[float, float] = {}
    last_spacing: float | None = None
    for x_value in sorted(grids):
        grid = grids[x_value]
        try:
            spacing = spacing_from_grid(lattice_vectors, grid, compact=True)
        except ValueError:
            continue
        if last_spacing is not None and spacing >= last_spacing:
            continue
        spacings[float(x_value)] = spacing
        last_spacing = spacing
    return spacings


def supercell_lattice_vectors(
    lattice_vectors: Sequence[Sequence[float]],
    supercell_matrix: Sequence[Sequence[int]],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return the Cartesian lattice vectors for a transformed supercell."""

    if len(supercell_matrix) != 3:
        raise ValueError("supercell_matrix must contain three rows.")
    for row in supercell_matrix:
        if len(row) != 3:
            raise ValueError("Each supercell matrix row must contain three values.")

    if len(lattice_vectors) != 3:
        raise ValueError("lattice_vectors must contain three vectors.")
    for vector in lattice_vectors:
        if len(vector) != 3:
            raise ValueError("Each lattice vector must have three components.")

    result: list[tuple[float, float, float]] = []
    for row in supercell_matrix:
        components: list[float] = []
        for axis in range(3):
            value = 0.0
            for column in range(3):
                value += float(row[column]) * float(lattice_vectors[column][axis])
            components.append(value)
        result.append((components[0], components[1], components[2]))

    return (result[0], result[1], result[2])


def equivalent_grid_for_supercell(
    reference_lattice: Sequence[Sequence[float]],
    reference_grid: tuple[int, int, int],
    supercell_lattice: Sequence[Sequence[float]],
) -> tuple[int, int, int]:
    """Return a supercell grid with approximately equivalent k-point density."""

    reference_reciprocal = reciprocal_lattice_vectors(reference_lattice)
    supercell_reciprocal = reciprocal_lattice_vectors(supercell_lattice)

    grid: list[int] = []
    for reference_count, reference_vector, supercell_vector in zip(
        reference_grid,
        reference_reciprocal,
        supercell_reciprocal,
        strict=True,
    ):
        count = int(reference_count)
        if count <= 0:
            raise ValueError("reference_grid values must be positive integers.")
        reference_magnitude = _norm(reference_vector)
        if reference_magnitude <= 0.0:
            raise ValueError("reference_lattice must define non-zero reciprocal vectors.")

        ratio = _norm(supercell_vector) / reference_magnitude
        grid.append(max(1, int(math.ceil((float(count) * ratio) - 1e-12))))

    return (grid[0], grid[1], grid[2])


def _angle_degrees(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    denominator = _norm(lhs) * _norm(rhs)
    if denominator <= 0.0:
        raise ValueError("Cannot compute angle from zero-length lattice vector.")
    cosine = _dot(lhs, rhs) / denominator
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))
