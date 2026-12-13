"""What a site's point symmetry says about a muon there and about a hop through it.

The force and curvature functions take the site-symmetry group as Cartesian rotation
matrices: the rotation parts of the operations that fix the site, the identity
included. A muon at the site feels a force that each of them leaves unchanged, and a
curvature tensor (the Hessian of its energy) that each leaves unchanged under
``R H Rᵀ``.

:func:`site_pair_action` finds that group from a crystal's operations and records
what each operation does to a hop's two endpoints; :func:`judge_site` turns that
into a verdict on the site as a direct saddle of the hop. A direct saddle is a
nondegenerate stationary point with one unstable mode whose two steepest-descent
branches end at the two endpoints; every operation fixing it maps the pair of
endpoints onto itself. All of this is about an energy surface with the host's
symmetry: it measures no energy, curvature or path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from mufinder.science.lattice import nearest_image_deltas

#: Eigenvalues of an averaging projector are 0 or 1; this splits them.
_PROJECTOR_EIGENVALUE_SPLIT = 0.5


def _as_rotations(rotations: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    array = np.asarray(rotations, dtype=float).reshape(-1, 3, 3)
    if array.shape[0] == 0:
        return np.eye(3).reshape(1, 3, 3)
    return array


def _distinct(rotations: np.ndarray) -> np.ndarray:
    """One copy of each rotation, so averaging weighs the group's elements equally."""

    kept: list[np.ndarray] = []
    for rotation in rotations:
        if not any(np.allclose(rotation, other, atol=1e-6) for other in kept):
            kept.append(rotation)
    return np.array(kept)


def _unit(direction: Sequence[float] | np.ndarray) -> np.ndarray:
    vector = np.asarray(direction, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("A hop direction must be a non-zero vector.")
    return vector / norm


def cartesian_rotations(
    rotations_fractional: Sequence[np.ndarray] | np.ndarray, lattice: np.ndarray
) -> np.ndarray:
    """Fractional rotation parts as Cartesian rotations, each made exactly orthogonal.

    ``lattice`` holds the lattice vectors as rows (``cartesian = fractional @ lattice``).
    A rotation ``R`` acting on fractional columns acts on Cartesian columns as
    ``Lᵀ R L⁻ᵀ``; the nearest orthogonal matrix removes the noise of a cell that
    is symmetric only to the symmetry tolerance.
    """

    lattice_t = np.asarray(lattice, dtype=float).T
    inverse_t = np.linalg.inv(lattice_t)
    out = []
    for rotation in np.asarray(rotations_fractional, dtype=float).reshape(-1, 3, 3):
        cartesian = lattice_t @ rotation @ inverse_t
        u, _s, vt = np.linalg.svd(cartesian)
        out.append(u @ vt)
    return np.array(out).reshape(-1, 3, 3)


def invariant_vector_projector(rotations: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    """The projector onto the vectors every rotation leaves unchanged: the group average."""

    group = _distinct(_as_rotations(rotations))
    projector = group.mean(axis=0)
    return 0.5 * (projector + projector.T)


def free_force_components(rotations: Sequence[np.ndarray] | np.ndarray) -> int:
    """How many force components the site symmetry leaves free (0 to 3)."""

    eigenvalues = np.linalg.eigvalsh(invariant_vector_projector(rotations))
    return int(np.count_nonzero(eigenvalues > _PROJECTOR_EIGENVALUE_SPLIT))


def force_along_is_zero(
    rotations: Sequence[np.ndarray] | np.ndarray,
    direction: Sequence[float] | np.ndarray,
    *,
    tolerance: float,
) -> bool:
    """Whether symmetry makes the force's component along ``direction`` zero.

    True when the unit direction's projection onto the invariant vectors is at
    most ``tolerance`` long.
    """

    projected = invariant_vector_projector(rotations) @ _unit(direction)
    return bool(np.linalg.norm(projected) <= tolerance)


def invariant_symmetric_tensors(
    rotations: Sequence[np.ndarray] | np.ndarray,
) -> tuple[np.ndarray, ...]:
    """An orthonormal (Frobenius) basis of the symmetric tensors every rotation leaves unchanged.

    Each of the six basis symmetric matrices is averaged over the group
    (``R H Rᵀ``); the averages span the invariant tensors.
    """

    group = _distinct(_as_rotations(rotations))
    averaged = []
    for i in range(3):
        for j in range(i, 3):
            basis = np.zeros((3, 3))
            basis[i, j] = basis[j, i] = 1.0
            basis /= np.linalg.norm(basis)
            mean = np.mean([rotation @ basis @ rotation.T for rotation in group], axis=0)
            averaged.append(mean.reshape(9))
    _u, singular, vt = np.linalg.svd(np.array(averaged))
    rank = int(np.count_nonzero(singular > _PROJECTOR_EIGENVALUE_SPLIT))
    tensors = []
    for row in vt[:rank]:
        tensor = row.reshape(3, 3)
        tensors.append(0.5 * (tensor + tensor.T))
    return tuple(tensors)


def curvature_tied_along(
    rotations: Sequence[np.ndarray] | np.ndarray,
    direction: Sequence[float] | np.ndarray,
    *,
    tolerance: float,
) -> bool:
    """Whether symmetry ties the curvature along ``direction`` to a transverse curvature.

    True when, for every invariant tensor ``H``, the unit direction ``d`` is an
    eigenvector of ``H`` and its eigenvalue ``λ = dᵀHd`` is also an eigenvalue of
    ``H`` restricted to the plane perpendicular to ``d``. That restriction is the
    2×2 block ``K``; ``det(K − λI)`` is a quadratic form on the invariant tensors,
    so it vanishes for all of them exactly when its symmetric (polarised)
    coefficients on a basis vanish. A direction that is not an eigenvector of
    every invariant tensor is not tied.
    """

    d = _unit(direction)
    basis = invariant_symmetric_tensors(rotations)
    # Two unit vectors completing an orthonormal frame with d.
    helper = np.eye(3)[int(np.argmin(np.abs(d)))]
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)

    blocks = []
    for tensor in basis:
        eigenvalue = float(d @ tensor @ d)
        if np.linalg.norm(tensor @ d - eigenvalue * d) > tolerance:
            return False
        blocks.append(
            np.array(
                [
                    [e1 @ tensor @ e1 - eigenvalue, e1 @ tensor @ e2],
                    [e2 @ tensor @ e1, e2 @ tensor @ e2 - eigenvalue],
                ]
            )
        )
    for a, block_a in enumerate(blocks):
        for block_b in blocks[a:]:
            polarised = 0.5 * (
                block_a[0, 0] * block_b[1, 1] + block_b[0, 0] * block_a[1, 1]
            ) - 0.5 * (block_a[0, 1] * block_b[1, 0] + block_b[0, 1] * block_a[1, 0])
            if abs(polarised) > tolerance:
                return False
    return True


def common_fixed_dimension(rotations: Sequence[np.ndarray] | np.ndarray) -> int:
    """The dimension of the directions every rotation leaves unchanged: 3 for none given.

    For operations that fix two points and a third, it says whether the three share
    a fixed line (1) or plane (2).
    """

    array = np.asarray(rotations, dtype=float).reshape(-1, 3, 3)
    if array.shape[0] == 0:
        return 3
    stacked = np.concatenate([rotation - np.eye(3) for rotation in array], axis=0)
    singular = np.linalg.svd(stacked, compute_uv=False)
    rank = int(np.count_nonzero(singular > 1e-6))
    return 3 - rank


#: A lattice-vector-rotation residual above this means the cell is not symmetric
#: enough for the operation to be a Cartesian rotation.
ORTHOGONALITY_TOLERANCE = 1e-2
#: A distance between the tolerance and this multiple of it is ambiguous: neither a
#: match nor clearly not one, so the site symmetry is not established.
AMBIGUITY_FACTOR = 2.0


class OperationKind(StrEnum):
    """The kind of point operation, by its Cartesian rotation part."""

    IDENTITY = "identity"
    INVERSION = "inversion"
    MIRROR = "mirror"
    ROTATION = "rotation"
    ROTOINVERSION = "rotoinversion"


class PairAction(StrEnum):
    """What one site-symmetry operation does to a hop's two endpoints."""

    FIXES_BOTH = "fixes_both"
    SWAPS = "swaps"
    FIXES_INITIAL = "fixes_initial"
    FIXES_FINAL = "fixes_final"
    MOVES_PAIR = "moves_pair"

    @property
    def keeps_pair(self) -> bool:
        return self in (PairAction.FIXES_BOTH, PairAction.SWAPS)


@dataclass(frozen=True, slots=True)
class SiteOperation:
    """One operation of a site's symmetry group, lifted to fix the site."""

    rotation_cartesian: tuple[tuple[float, float, float], ...]
    kind: OperationKind
    #: The axis order for a rotation or rotoinversion (2, 3, 4 or 6); 1 otherwise.
    order: int
    action: PairAction


@dataclass(frozen=True, slots=True)
class SitePairAction:
    """A site's symmetry group and its action on a hop's endpoint pair.

    ``determined`` is False when the group could not be established at the working
    tolerance: an ambiguous site or endpoint match, a rotation that is not
    orthogonal in Cartesian space, or a group or pair action that does not compose.
    ``reason`` then says which.
    """

    determined: bool
    operations: tuple[SiteOperation, ...] = ()
    #: Indices, into the operations given, of those that fix the site.
    operation_indices: tuple[int, ...] = ()
    reason: str = ""


def operation_kind(rotation_cartesian: np.ndarray) -> tuple[OperationKind, int]:
    """The kind and axis order of an orthogonal Cartesian rotation part."""

    rotation = np.asarray(rotation_cartesian, dtype=float).reshape(3, 3)
    improper = float(np.linalg.det(rotation)) < 0.0
    proper = -rotation if improper else rotation
    cosine = float(np.clip((np.trace(proper) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-6:
        return (OperationKind.INVERSION, 1) if improper else (OperationKind.IDENTITY, 1)
    order = int(round(2.0 * np.pi / angle))
    if not improper:
        return OperationKind.ROTATION, order
    if order == 2:
        return OperationKind.MIRROR, 1
    return OperationKind.ROTOINVERSION, order


def _match(
    image: np.ndarray, start: np.ndarray, end: np.ndarray, lattice: np.ndarray, tolerance: float
) -> str | None:
    """``"A"``, ``"B"`` or ``""`` (neither) for an endpoint image; ``None`` if ambiguous."""

    to_start = float(np.linalg.norm((image - start) @ lattice))
    to_end = float(np.linalg.norm((image - end) @ lattice))
    on_start = to_start <= tolerance
    on_end = to_end <= tolerance
    if on_start and on_end:
        return None
    if on_start:
        return "A" if to_end > AMBIGUITY_FACTOR * tolerance else None
    if on_end:
        return "B" if to_start > AMBIGUITY_FACTOR * tolerance else None
    if min(to_start, to_end) <= AMBIGUITY_FACTOR * tolerance:
        return None
    return ""


_ACTIONS = {
    ("A", "B"): PairAction.FIXES_BOTH,
    ("B", "A"): PairAction.SWAPS,
    ("A", ""): PairAction.FIXES_INITIAL,
    ("", "B"): PairAction.FIXES_FINAL,
}


def site_pair_action(
    point_fractional: Sequence[float] | np.ndarray,
    start_fractional: Sequence[float] | np.ndarray,
    end_fractional: Sequence[float] | np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    lattice: np.ndarray,
    *,
    tolerance_ang: float,
) -> SitePairAction:
    """The operations that fix the point and what each does to the endpoints.

    Every position is unwrapped and fractional in the cell whose lattice vectors are
    the rows of ``lattice``. Each operation ``x -> R x + t`` that fixes the point up
    to a lattice vector ``s`` is lifted once, to ``x -> R x + t - s``, and that same
    map is applied to both endpoints, so a point is never credited with an exchange
    that only a different periodic copy of the operation performs.
    """

    lattice = np.asarray(lattice, dtype=float).reshape(3, 3)
    point = np.asarray(point_fractional, dtype=float).reshape(3)
    start = np.asarray(start_fractional, dtype=float).reshape(3)
    end = np.asarray(end_fractional, dtype=float).reshape(3)
    rotations = np.asarray(rotations, dtype=float).reshape(-1, 3, 3)
    translations = np.asarray(translations, dtype=float).reshape(-1, 3)
    tolerance = float(tolerance_ang)

    images = np.einsum("nij,j->ni", rotations, point) + translations
    # The lattice shift to each image's nearest copy in the lattice metric: rounding
    # each component alone can miss it in a sheared cell.
    to_point = nearest_image_deltas(images, np.broadcast_to(point, images.shape), lattice)
    shifts = np.rint(images - point + to_point)
    residuals = np.linalg.norm((images - shifts - point) @ lattice, axis=1)
    if np.any((residuals > tolerance) & (residuals <= AMBIGUITY_FACTOR * tolerance)):
        return SitePairAction(determined=False, reason="An operation nearly fixes the position.")
    members = [int(index) for index in np.flatnonzero(residuals <= tolerance)]

    lattice_t = lattice.T
    inverse_t = np.linalg.inv(lattice_t)
    operations: list[SiteOperation] = []
    kept_indices: list[int] = []
    seen: list[np.ndarray] = []
    for index in members:
        rotation = rotations[index]
        if any(np.allclose(rotation, other, atol=1e-6) for other in seen):
            continue
        seen.append(rotation)
        cartesian = lattice_t @ rotation @ inverse_t
        if np.linalg.norm(cartesian @ cartesian.T - np.eye(3)) > ORTHOGONALITY_TOLERANCE:
            return SitePairAction(
                determined=False, reason="An operation is not a rotation of this cell."
            )
        u, _s, vt = np.linalg.svd(cartesian)
        orthogonal = u @ vt
        lifted = translations[index] - shifts[index]
        start_to = _match(rotation @ start + lifted, start, end, lattice, tolerance)
        end_to = _match(rotation @ end + lifted, start, end, lattice, tolerance)
        if start_to is None or end_to is None:
            return SitePairAction(
                determined=False, reason="An endpoint's image is ambiguous at the tolerance."
            )
        if start_to and start_to == end_to:
            return SitePairAction(
                determined=False, reason="An operation sends both endpoints to one."
            )
        action = _ACTIONS.get((start_to, end_to), PairAction.MOVES_PAIR)
        kind, order = operation_kind(orthogonal)
        operations.append(
            SiteOperation(
                rotation_cartesian=tuple(
                    (float(row[0]), float(row[1]), float(row[2])) for row in orthogonal
                ),
                kind=kind,
                order=order,
                action=action,
            )
        )
        kept_indices.append(index)

    if not operations:
        return SitePairAction(determined=False, reason="Not even the identity fixes the position.")
    reason = _composition_failure(seen, operations)
    if reason:
        return SitePairAction(determined=False, reason=reason)
    return SitePairAction(
        determined=True, operations=tuple(operations), operation_indices=tuple(kept_indices)
    )


def _composition_failure(rotations: list[np.ndarray], operations: list[SiteOperation]) -> str:
    """Why the operations are not a group with a consistent pair action; empty when they are."""

    def key(rotation: np.ndarray) -> tuple[int, ...]:
        # Rotations in a lattice basis are integer matrices; a scale keeps others distinct.
        return tuple(int(value) for value in np.rint(np.asarray(rotation) * 1e6).ravel())

    index_of = {key(rotation): index for index, rotation in enumerate(rotations)}
    sign = {PairAction.FIXES_BOTH: 1, PairAction.SWAPS: -1}
    for first, rotation_a in enumerate(rotations):
        for second, rotation_b in enumerate(rotations):
            product = index_of.get(key(rotation_a @ rotation_b))
            if product is None:
                return "The operations that fix the position do not form a group."
            action_a = operations[first].action
            action_b = operations[second].action
            action_ab = operations[product].action
            if action_a.keeps_pair and action_b.keeps_pair:
                if not action_ab.keeps_pair or sign[action_ab] != sign[action_a] * sign[action_b]:
                    return "The operations' actions on the endpoints do not compose."
    return ""


class SiteVerdict(StrEnum):
    """What a site's symmetry says about it as a direct saddle of a hop, in search order."""

    ZERO_FORCE_AT_MIDPOINT = "zero_force_at_midpoint"
    EXCHANGE_AXIS = "exchange_axis"
    EXCHANGE_PLANE = "exchange_plane"
    LINE_THROUGH_BOTH_SITES = "line_through_both_sites"
    PLANE_THROUGH_BOTH_SITES = "plane_through_both_sites"
    GEOMETRIC_SEED = "geometric_seed"
    SYMMETRY_UNDETERMINED = "symmetry_undetermined"
    NOT_A_DIRECT_SADDLE = "not_a_direct_saddle"


class Exclusion(StrEnum):
    """Why a site cannot be a direct saddle of the hop."""

    PAIR_MOVED = "pair_moved"
    ON_INITIAL_SITE = "on_initial_site"
    ON_FINAL_SITE = "on_final_site"
    BEYOND_AN_ENDPOINT = "beyond_an_endpoint"


@dataclass(frozen=True, slots=True)
class EndpointElement:
    """A mirror or rotation axis of the site that contains one endpoint only."""

    kind: OperationKind
    order: int
    #: ``"initial"`` or ``"final"``.
    endpoint: str


@dataclass(frozen=True, slots=True)
class SiteJudgement:
    """The verdict on one position of a hop, with the facts behind it."""

    verdict: SiteVerdict
    exclusion: Exclusion | None = None
    #: The operation named when one moves the endpoint pair: its kind and axis order.
    moving_operation: tuple[OperationKind, int] | None = None
    #: Force components the site symmetry leaves free (0 to 3); ``None`` if undetermined.
    free_force_components: int | None = None
    #: The site symmetry leaves no force component along the straight hop direction.
    along_hop_force_zero: bool = False
    #: 1 or 2 when the operations fixing both endpoints (other than the identity) fix a
    #: common line or plane through the site and both endpoints.
    through_both_dimension: int | None = None
    endpoint_elements: tuple[EndpointElement, ...] = ()
    #: How many operations fix the site, the identity included (0 if undetermined).
    operation_count: int = 0
    #: Some operation of the site swaps the endpoints.
    swaps_endpoints: bool = False


#: The order in which an operation moving the pair is named, simplest first.
_NAMING_ORDER = (
    OperationKind.INVERSION,
    OperationKind.MIRROR,
    OperationKind.ROTATION,
    OperationKind.ROTOINVERSION,
)


def judge_site(
    action: SitePairAction,
    point_cartesian: Sequence[float] | np.ndarray,
    start_cartesian: Sequence[float] | np.ndarray,
    end_cartesian: Sequence[float] | np.ndarray,
    *,
    tolerance_ang: float,
    coincidence_tolerance_ang: float,
) -> SiteJudgement:
    """The verdict on a position, by the precedence the chooser states.

    Undetermined symmetry first. Then the exclusions of a direct saddle: the position
    coincides with an endpoint; an operation moves the endpoint pair; or every
    operation fixes both endpoints, they share a fixed line, and the position lies
    beyond one of them on it. Then the pair-keeping verdicts by whether an operation
    swaps the endpoints and by the free force components.
    """

    if not action.determined:
        return SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED)
    point = np.asarray(point_cartesian, dtype=float).reshape(3)
    start = np.asarray(start_cartesian, dtype=float).reshape(3)
    end = np.asarray(end_cartesian, dtype=float).reshape(3)
    chord = end - start
    length = float(np.linalg.norm(chord))
    if length <= tolerance_ang:
        return SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED)

    rotations = np.array([op.rotation_cartesian for op in action.operations], dtype=float)
    free = free_force_components(rotations)
    swaps = any(op.action is PairAction.SWAPS for op in action.operations)
    direction_tolerance = 2.0 * float(tolerance_ang) / length
    along_zero = (
        swaps or free == 0 or force_along_is_zero(rotations, chord, tolerance=direction_tolerance)
    )
    fixing = [
        np.array(op.rotation_cartesian)
        for op in action.operations
        if op.action is PairAction.FIXES_BOTH and op.kind is not OperationKind.IDENTITY
    ]
    through_both = common_fixed_dimension(fixing) if fixing else None
    elements = tuple(
        dict.fromkeys(
            EndpointElement(
                kind=op.kind,
                order=op.order,
                endpoint="initial" if op.action is PairAction.FIXES_INITIAL else "final",
            )
            for op in action.operations
            if op.action in (PairAction.FIXES_INITIAL, PairAction.FIXES_FINAL)
            and op.kind in (OperationKind.MIRROR, OperationKind.ROTATION)
        )
    )
    facts = {
        "free_force_components": free,
        "along_hop_force_zero": along_zero,
        "through_both_dimension": through_both,
        "endpoint_elements": elements,
        "operation_count": len(action.operations),
        "swaps_endpoints": swaps,
    }
    excluded = SiteVerdict.NOT_A_DIRECT_SADDLE

    if float(np.linalg.norm(point - start)) <= coincidence_tolerance_ang:
        return SiteJudgement(verdict=excluded, exclusion=Exclusion.ON_INITIAL_SITE, **facts)
    if float(np.linalg.norm(point - end)) <= coincidence_tolerance_ang:
        return SiteJudgement(verdict=excluded, exclusion=Exclusion.ON_FINAL_SITE, **facts)
    movers = [op for op in action.operations if not op.action.keeps_pair]
    if movers:
        named = min(
            movers, key=lambda op: (_NAMING_ORDER.index(op.kind), op.order, op.action.value)
        )
        return SiteJudgement(
            verdict=excluded,
            exclusion=Exclusion.PAIR_MOVED,
            moving_operation=(named.kind, named.order),
            **facts,
        )
    if not swaps and free == 1:
        along = float(np.dot(point - start, chord)) / length**2
        margin = float(tolerance_ang) / length
        if along < -margin or along > 1.0 + margin:
            return SiteJudgement(verdict=excluded, exclusion=Exclusion.BEYOND_AN_ENDPOINT, **facts)
    if swaps:
        verdicts = {
            0: SiteVerdict.ZERO_FORCE_AT_MIDPOINT,
            1: SiteVerdict.EXCHANGE_AXIS,
            2: SiteVerdict.EXCHANGE_PLANE,
        }
    else:
        verdicts = {
            1: SiteVerdict.LINE_THROUGH_BOTH_SITES,
            2: SiteVerdict.PLANE_THROUGH_BOTH_SITES,
            3: SiteVerdict.GEOMETRIC_SEED,
        }
    verdict = verdicts.get(free)
    if verdict is None:
        # Not reachable for an exact group with distinct endpoints.
        return SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED)
    return SiteJudgement(verdict=verdict, **facts)
