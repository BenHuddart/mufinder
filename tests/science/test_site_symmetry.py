"""A site's point symmetry: force, curvature and the verdict on a hop, on explicit groups."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mufinder.science.site_symmetry import (
    EndpointElement,
    Exclusion,
    OperationKind,
    PairAction,
    SiteVerdict,
    cartesian_rotations,
    common_fixed_dimension,
    curvature_tied_along,
    force_along_is_zero,
    free_force_components,
    invariant_symmetric_tensors,
    judge_site,
    operation_kind,
    site_pair_action,
)

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
TOL = 1e-8


def _rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def _mirror(normal: np.ndarray) -> np.ndarray:
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    return np.eye(3) - 2.0 * np.outer(normal, normal)


def _closure(*generators: np.ndarray) -> np.ndarray:
    group = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        new = []
        for element, generator in itertools.product(frontier, generators):
            product = generator @ element
            if not any(np.allclose(product, known, atol=1e-9) for known in group):
                group.append(product)
                new.append(product)
        frontier = new
    return np.array(group)


GROUPS = {
    "1": _closure(),
    "m": _closure(_mirror(Z)),
    "2": _closure(_rotation_about(Z, np.pi)),
    "mm2": _closure(_mirror(X), _mirror(Y)),
    "mmm": _closure(_mirror(X), _mirror(Y), _mirror(Z)),
    "4mm": _closure(_rotation_about(Z, np.pi / 2), _mirror(X)),
    "3m": _closure(_rotation_about(Z, 2 * np.pi / 3), _mirror(X)),
    "6/mmm": _closure(_rotation_about(Z, np.pi / 3), _mirror(Z), _mirror(X)),
    "m-3m": _closure(
        _rotation_about(Z, np.pi / 2), _rotation_about(np.ones(3), 2 * np.pi / 3), -np.eye(3)
    ),
}


def test_the_groups_have_their_orders() -> None:
    orders = {name: len(group) for name, group in GROUPS.items()}
    assert orders == {
        "1": 1,
        "m": 2,
        "2": 2,
        "mm2": 4,
        "mmm": 8,
        "4mm": 8,
        "3m": 6,
        "6/mmm": 24,
        "m-3m": 48,
    }


@pytest.mark.parametrize(
    ("group", "free"),
    [
        ("1", 3),
        ("m", 2),
        ("2", 1),
        ("mm2", 1),
        ("mmm", 0),
        ("4mm", 1),
        ("3m", 1),
        ("6/mmm", 0),
        ("m-3m", 0),
    ],
)
def test_free_force_components_are_the_vectors_the_site_symmetry_leaves_invariant(
    group, free
) -> None:
    assert free_force_components(GROUPS[group]) == free


@pytest.mark.parametrize(
    ("group", "direction", "zero"),
    [
        ("1", X, False),
        ("m", Z, True),  # hop normal to the mirror
        ("m", X, False),  # hop in the mirror
        ("2", X, True),  # hop perpendicular to the axis
        ("2", Z, False),  # hop along the axis
        ("mm2", X, True),
        ("mm2", Z, False),
        ("mmm", np.array([1.0, 2.0, 3.0]), True),
        ("4mm", X, True),
        ("4mm", Z, False),
        ("3m", Y, True),
        ("3m", Z, False),
        ("6/mmm", X, True),
        ("m-3m", np.array([1.0, 2.0, 3.0]), True),
    ],
)
def test_the_force_along_the_hop_is_zero_when_no_invariant_vector_has_a_component_on_it(
    group, direction, zero
) -> None:
    assert force_along_is_zero(GROUPS[group], direction, tolerance=TOL) is zero


@pytest.mark.parametrize(
    ("group", "direction", "tied"),
    [
        ("1", X, False),
        ("m", Z, False),  # hop normal to the mirror: an eigenvector, not degenerate
        ("m", X, False),  # hop in the mirror: not an eigenvector of every invariant tensor
        ("2", X, False),  # perpendicular to the axis: not an eigenvector
        ("2", Z, False),  # along the axis: an eigenvector, not degenerate
        ("mm2", X, False),
        ("mm2", Z, False),
        ("mmm", X, False),
        ("mmm", np.array([1.0, 1.0, 0.0]), False),  # not an eigenvector at all
        ("4mm", X, True),  # perpendicular to the fourfold axis
        ("4mm", np.array([1.0, 1.0, 0.0]), True),
        ("4mm", Z, False),  # along the fourfold axis
        ("4mm", np.array([1.0, 0.0, 1.0]), False),  # oblique: not an eigenvector
        ("3m", X, True),
        ("3m", Z, False),
        ("6/mmm", Y, True),
        ("6/mmm", Z, False),
        ("m-3m", X, True),
        ("m-3m", np.array([1.0, 2.0, 3.0]), True),
    ],
)
def test_curvature_along_the_hop_is_tied_to_a_transverse_one_only_where_symmetry_forces_it(
    group, direction, tied
) -> None:
    assert curvature_tied_along(GROUPS[group], direction, tolerance=TOL) is tied


def test_the_facts_do_not_depend_on_the_frame() -> None:
    # The same 4mm site with its axis along (1, 2, 2)/3 instead of z.
    q = np.linalg.qr(np.array([[1.0, 2.0, 2.0], [2.0, -1.0, 0.5], [0.3, 0.1, 1.0]]).T)[0]
    turned = np.array([q @ rotation @ q.T for rotation in GROUPS["4mm"]])
    axis, across = q @ Z, q @ X

    assert free_force_components(turned) == 1
    assert force_along_is_zero(turned, across, tolerance=TOL)
    assert curvature_tied_along(turned, across, tolerance=TOL)
    assert not curvature_tied_along(turned, axis, tolerance=TOL)


def test_invariant_tensors_span_what_the_point_group_allows() -> None:
    dims = {name: len(invariant_symmetric_tensors(group)) for name, group in GROUPS.items()}
    assert dims == {
        "1": 6,
        "m": 4,
        "2": 4,
        "mm2": 3,
        "mmm": 3,
        "4mm": 2,
        "3m": 2,
        "6/mmm": 2,
        "m-3m": 1,
    }


def test_a_slightly_imperfect_site_keeps_its_facts_within_the_tolerance() -> None:
    noisy = np.array(
        [r + 1e-5 * np.sin(np.arange(9) + i).reshape(3, 3) for i, r in enumerate(GROUPS["4mm"])]
    )
    direction = X + np.array([0.0, 2e-5, 0.0])

    assert force_along_is_zero(noisy, direction, tolerance=1e-3)
    assert curvature_tied_along(noisy, direction, tolerance=1e-3)
    assert not curvature_tied_along(noisy, Z, tolerance=1e-3)


def test_the_common_fixed_set_of_endpoint_fixing_operations_is_a_line_or_a_plane() -> None:
    assert common_fixed_dimension([_mirror(Z)]) == 2
    assert common_fixed_dimension([_rotation_about(Z, np.pi)]) == 1
    assert common_fixed_dimension([_mirror(X), _mirror(Y)]) == 1
    assert common_fixed_dimension([]) == 3


def test_fractional_rotations_become_orthogonal_cartesian_ones() -> None:
    # A hexagonal sixfold axis is an integer matrix in fractional coordinates.
    lattice = np.array([[3.0, 0.0, 0.0], [-1.5, 1.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 5.0]])
    sixfold = np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]])

    (rotation,) = cartesian_rotations([sixfold], lattice)

    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-12)
    assert rotation == pytest.approx(
        _rotation_about(Z, np.pi / 3), abs=1e-12
    ) or rotation == pytest.approx(_rotation_about(Z, -np.pi / 3), abs=1e-12)
    # A fractional image maps as its Cartesian image does.
    f = np.array([0.2, 0.7, 0.1])
    assert (sixfold @ f) @ lattice == pytest.approx(rotation @ (f @ lattice))


# ---------------------------------------------------------------------------
# The pair action and the verdict
# ---------------------------------------------------------------------------

CELL = 10.0 * np.eye(3)
P = np.array([0.5, 0.5, 0.5])
SITE_TOLERANCE = 0.01
COINCIDENCE = 0.05


def _operations_fixing(point, rotations):
    """``(R, t)`` in fractional coordinates of :data:`CELL`, each fixing ``point``."""

    rotations = np.asarray(rotations, dtype=float)
    translations = np.array([point - rotation @ point for rotation in rotations])
    return rotations, translations


def _judge(rotations, start, end, *, point=P, translations=None, lattice=CELL):
    if translations is None:
        rotations, translations = _operations_fixing(point, rotations)
    action = site_pair_action(
        point, start, end, rotations, translations, lattice, tolerance_ang=SITE_TOLERANCE
    )
    judgement = judge_site(
        action,
        np.asarray(point) @ lattice,
        np.asarray(start) @ lattice,
        np.asarray(end) @ lattice,
        tolerance_ang=SITE_TOLERANCE,
        coincidence_tolerance_ang=COINCIDENCE,
    )
    return action, judgement


def _pair(direction, half=0.1, centre=P):
    unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    return centre - half * unit, centre + half * unit


@pytest.mark.parametrize(
    ("group", "direction", "verdict"),
    [
        ("m", Z, SiteVerdict.EXCHANGE_PLANE),  # mirror normal to the hop
        ("m", X, SiteVerdict.PLANE_THROUGH_BOTH_SITES),  # mirror containing the hop
        ("2", X, SiteVerdict.EXCHANGE_AXIS),  # twofold perpendicular to the hop
        ("2", Z, SiteVerdict.LINE_THROUGH_BOTH_SITES),  # twofold along the hop
        ("mmm", X, SiteVerdict.ZERO_FORCE_AT_MIDPOINT),  # a chord along a mirror normal
        ("mm2", X, SiteVerdict.EXCHANGE_AXIS),
        ("4mm", Z, SiteVerdict.LINE_THROUGH_BOTH_SITES),  # axial pair
        ("4mm", X, SiteVerdict.NOT_A_DIRECT_SADDLE),  # basal pair
        ("3m", Z, SiteVerdict.LINE_THROUGH_BOTH_SITES),
        ("3m", Y, SiteVerdict.NOT_A_DIRECT_SADDLE),
        ("6/mmm", X, SiteVerdict.NOT_A_DIRECT_SADDLE),
        ("6/mmm", Z, SiteVerdict.ZERO_FORCE_AT_MIDPOINT),
        ("m-3m", X, SiteVerdict.NOT_A_DIRECT_SADDLE),
        ("m-3m", np.array([1.0, 2.0, 3.0]), SiteVerdict.NOT_A_DIRECT_SADDLE),
        ("1", np.array([1.0, 2.0, 3.0]), SiteVerdict.GEOMETRIC_SEED),
    ],
)
def test_the_verdict_follows_what_the_site_group_does_to_the_pair(
    group, direction, verdict
) -> None:
    _action, judgement = _judge(GROUPS[group], *_pair(direction))
    assert judgement.verdict is verdict


def test_a_threefold_moves_a_basal_pair_and_fixes_an_axial_one() -> None:
    threefold = _closure(_rotation_about(Z, 2 * np.pi / 3))

    _action, basal = _judge(threefold, *_pair(X))
    _action, axial = _judge(threefold, *_pair(Z))

    assert basal.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert basal.exclusion is Exclusion.PAIR_MOVED
    assert basal.moving_operation == (OperationKind.ROTATION, 3)
    assert axial.verdict is SiteVerdict.LINE_THROUGH_BOTH_SITES


def test_a_two_fold_on_the_hop_line_beyond_an_endpoint_is_not_a_direct_saddle() -> None:
    start, end = P + 0.1 * Z, P + 0.3 * Z

    _action, judgement = _judge(GROUPS["2"], start, end)

    assert judgement.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert judgement.exclusion is Exclusion.BEYOND_AN_ENDPOINT
    # The force along the straight hop is not constrained there.
    assert not judgement.along_hop_force_zero


def test_inversion_off_the_midpoint_moves_the_pair_and_still_zeroes_the_force() -> None:
    inversion = _closure(-np.eye(3))

    _action, judgement = _judge(inversion, P + 0.1 * X, P + 0.3 * X)

    assert judgement.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert judgement.moving_operation == (OperationKind.INVERSION, 1)
    assert judgement.free_force_components == 0
    assert judgement.along_hop_force_zero


def test_a_mirror_through_one_endpoint_is_named_and_moves_the_pair() -> None:
    start = P + 0.1 * X  # in the mirror z = 1/2
    end = P + 0.1 * X + 0.1 * Z

    action, judgement = _judge(GROUPS["m"], start, end)

    assert [op.action for op in action.operations] == [
        PairAction.FIXES_BOTH,
        PairAction.FIXES_INITIAL,
    ]
    assert judgement.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert judgement.endpoint_elements == (EndpointElement(OperationKind.MIRROR, 1, "initial"),)


def test_mm2_with_a_diagonal_pair_swaps_by_the_twofold_and_moves_by_the_mirrors() -> None:
    action, judgement = _judge(GROUPS["mm2"], *_pair(np.array([1.0, 1.0, 0.0])))

    actions = sorted(op.action.value for op in action.operations)
    assert actions == ["fixes_both", "moves_pair", "moves_pair", "swaps"]
    assert judgement.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert judgement.moving_operation == (OperationKind.MIRROR, 1)
    assert judgement.swaps_endpoints


def test_a_position_on_an_endpoint_is_not_a_direct_saddle() -> None:
    start, end = P, P + 0.2 * X

    _action, judgement = _judge(GROUPS["1"], start, end)

    assert judgement.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert judgement.exclusion is Exclusion.ON_INITIAL_SITE


def test_a_fourfold_rotoinversion_swaps_an_axial_pair_at_the_midpoint() -> None:
    four_bar = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    group = _closure(four_bar)

    action, judgement = _judge(group, *_pair(Z))

    kinds = {(op.kind, op.order, op.action) for op in action.operations}
    assert (OperationKind.ROTOINVERSION, 4, PairAction.SWAPS) in kinds
    assert (OperationKind.ROTATION, 2, PairAction.FIXES_BOTH) in kinds
    assert judgement.verdict is SiteVerdict.ZERO_FORCE_AT_MIDPOINT


def test_a_skew_cell_uses_cartesian_rotations() -> None:
    # A twofold along the hexagonal a axis, (x, y, z) -> (x - y, -y, -z).
    lattice = np.array([[3.0, 0.0, 0.0], [-1.5, 1.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 5.0]])
    twofold = np.array([[1.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    point = np.array([0.2, 0.0, 0.0])
    group = np.array([np.eye(3), twofold])
    across = np.array([0.0, 0.2, 0.0]) @ np.linalg.inv(lattice)  # Cartesian y

    action, judgement = _judge(group, point - across, point + across, point=point, lattice=lattice)

    assert action.determined
    assert judgement.verdict is SiteVerdict.EXCHANGE_AXIS


def test_translated_images_are_judged_with_their_own_lift() -> None:
    # The same mirror hop one cell along a: the lift carries the shift.
    shift = np.array([1.0, 0.0, -2.0])
    point = P + shift
    rotations = np.array([np.eye(3), np.diag([1.0, 1.0, -1.0])])
    translations = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # z -> 1 - z, a cell copy

    _action, judgement = _judge(
        rotations, point - 0.1 * Z, point + 0.1 * Z, point=point, translations=translations
    )

    assert judgement.verdict is SiteVerdict.EXCHANGE_PLANE


# A strongly sheared, unreduced cell: b leans more than a whole a along x, and c is tilted.
SHEARED = np.array([[4.0, 0.0, 0.0], [6.5, 1.2, 0.0], [1.1, -0.7, 3.0]])


@pytest.mark.parametrize("shift", [(0, 0, 0), (2, -3, 1), (-4, 5, -2)])
def test_a_sheared_cell_finds_each_site_operation_s_lift_in_any_image(shift) -> None:
    # Inversion is a symmetry of every lattice. Its operation through p0 is given with a
    # translation several cells away, and p is a translated image of p0, so the lattice
    # shift fixing p is far from zero and must be found in the lattice metric.
    p0 = np.array([0.3, 0.2, 0.4])
    point = p0 + np.asarray(shift, dtype=float)
    rotations = np.array([np.eye(3), -np.eye(3)])
    translations = np.array([[0.0, 0.0, 0.0], 2.0 * p0 + np.array([3.0, -7.0, 2.0])])
    across = np.array([0.4, 0.3, 0.2]) @ np.linalg.inv(SHEARED)  # 0.54 Å, Cartesian
    noise = np.array([2e-5, -1e-5, 1.5e-5])  # well inside the tolerance

    action, judgement = _judge(
        rotations,
        point - across + noise,
        point + across,
        point=point,
        translations=translations,
        lattice=SHEARED,
    )

    assert action.determined
    assert [op.action for op in action.operations] == [PairAction.FIXES_BOTH, PairAction.SWAPS]
    assert judgement.verdict is SiteVerdict.ZERO_FORCE_AT_MIDPOINT

    # Off the midpoint the same lift sends the pair to a different pair.
    _action, off = _judge(
        rotations,
        point - across,
        point + 2.0 * across,
        point=point,
        translations=translations,
        lattice=SHEARED,
    )
    assert off.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert off.moving_operation == (OperationKind.INVERSION, 1)


def test_one_lift_per_operation_never_invents_an_exchange() -> None:
    # A mirror x -> -x. At x = 1/2 its lift is x -> 1 - x, which sends sites at
    # x = -0.2 and 0.2 elsewhere; only the lift x -> -x swaps them, and it does not
    # fix this point.
    rotations = np.array([np.eye(3), np.diag([-1.0, 1.0, 1.0])])
    translations = np.zeros((2, 3))
    point = np.array([0.5, 0.5, 0.5])
    start = np.array([-0.2, 0.5, 0.5])
    end = np.array([0.2, 0.5, 0.5])

    action, judgement = _judge(rotations, start, end, point=point, translations=translations)

    assert [op.action for op in action.operations] == [
        PairAction.FIXES_BOTH,
        PairAction.MOVES_PAIR,
    ]
    assert judgement.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE


def test_a_nonsymmorphic_operation_fixes_no_point() -> None:
    # A glide: mirror z with half a translation along a.
    rotations = np.array([np.eye(3), np.diag([1.0, 1.0, -1.0])])
    translations = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 1.0]])

    action, judgement = _judge(rotations, P - 0.1 * Z, P + 0.1 * Z, translations=translations)

    assert len(action.operations) == 1
    assert judgement.verdict is SiteVerdict.GEOMETRIC_SEED
    assert judgement.free_force_components == 3


@pytest.mark.parametrize(
    ("offset", "reason"),
    [
        (0.00075, "nearly fixes"),  # the mirror image is 1.5 tolerances away
    ],
)
def test_a_near_miss_leaves_the_symmetry_undetermined(offset, reason) -> None:
    rotations = np.array([np.eye(3), np.diag([1.0, 1.0, -1.0])])
    translations = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    point = P + offset * Z

    action, judgement = _judge(
        rotations, point - 0.1 * X, point + 0.1 * X, point=point, translations=translations
    )

    assert not action.determined and reason in action.reason
    assert judgement.verdict is SiteVerdict.SYMMETRY_UNDETERMINED


def test_an_ambiguous_endpoint_image_leaves_the_symmetry_undetermined() -> None:
    # The mirror maps the end to 0.015 Å from the start: neither a match nor a miss.
    start = P - 0.1 * Z
    end = P + 0.1 * Z + 0.0015 * Z

    action, judgement = _judge(GROUPS["m"], start, end)

    assert not action.determined and "ambiguous" in action.reason
    assert judgement.verdict is SiteVerdict.SYMMETRY_UNDETERMINED


def test_operations_that_are_not_a_group_leave_the_symmetry_undetermined() -> None:
    # A fourfold without its square.
    incomplete = np.array([np.eye(3), np.round(_rotation_about(Z, np.pi / 2))])

    action, judgement = _judge(incomplete, *_pair(Z))

    assert not action.determined and "group" in action.reason
    assert judgement.verdict is SiteVerdict.SYMMETRY_UNDETERMINED


@pytest.mark.parametrize("group", sorted(GROUPS))
@pytest.mark.parametrize(
    "direction", [X, Y, Z, np.array([1.0, 1.0, 0.0]), np.array([1.0, 2.0, 3.0])]
)
def test_the_stated_invariants_hold(group, direction) -> None:
    rotations = GROUPS[group]
    start, end = _pair(direction, centre=P + np.array([0.01, -0.02, 0.03]))
    action, judgement = _judge(rotations, start, end)
    unit = np.asarray(direction) / np.linalg.norm(direction)

    if len(action.operations) == 1:
        assert judgement.free_force_components == 3
    if all(op.action.keeps_pair for op in action.operations):
        # Every operation sends the hop direction to plus or minus itself, and the
        # midpoint lies in the common fixed set through the site.
        for op in action.operations:
            image = np.asarray(op.rotation_cartesian) @ unit
            assert np.allclose(image, unit) or np.allclose(image, -unit)
        projector = np.mean([np.asarray(op.rotation_cartesian) for op in action.operations], 0)
        offset = ((start + end) / 2 - P) @ CELL
        assert np.allclose(projector @ offset, offset, atol=1e-9)
        if judgement.free_force_components == 0:
            assert np.allclose(offset, 0.0)
    # Symmetry that ties the curvature along the hop to a transverse one moves the pair.
    if curvature_tied_along(rotations, direction, tolerance=TOL):
        assert any(not op.action.keeps_pair for op in action.operations)
    # A swap zeroes the force along the straight hop.
    if judgement.swaps_endpoints:
        assert judgement.along_hop_force_zero


@pytest.mark.parametrize(
    ("matrix", "kind", "order"),
    [
        (np.eye(3), OperationKind.IDENTITY, 1),
        (-np.eye(3), OperationKind.INVERSION, 1),
        (np.diag([1.0, 1.0, -1.0]), OperationKind.MIRROR, 1),
        (np.diag([-1.0, -1.0, 1.0]), OperationKind.ROTATION, 2),
        (_rotation_about(Z, 2 * np.pi / 3), OperationKind.ROTATION, 3),
        (_rotation_about(Z, -np.pi / 2), OperationKind.ROTATION, 4),
        (_rotation_about(Z, np.pi / 3), OperationKind.ROTATION, 6),
        (-_rotation_about(Z, 2 * np.pi / 3), OperationKind.ROTOINVERSION, 3),
        (-_rotation_about(Z, np.pi / 2), OperationKind.ROTOINVERSION, 4),
        (-_rotation_about(Z, np.pi / 3), OperationKind.ROTOINVERSION, 6),
    ],
)
def test_operations_are_named_by_kind_and_order(matrix, kind, order) -> None:
    assert operation_kind(matrix) == (kind, order)
