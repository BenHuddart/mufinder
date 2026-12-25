"""The bonds and the view of a Photo mode figure."""

from __future__ import annotations

from dataclasses import replace

from ase.utils import rotate
import numpy as np
import pytest

from mufinder.domain.photos import (
    AtomStyle,
    BondStyle,
    PhotoAtom,
    PhotoBond,
    PhotoCamera,
    PhotoDrawing,
    PhotoEdits,
    PhotoScene,
    pair_of,
)
from mufinder.science.photo_scene import (
    at_angles,
    bonded_groups,
    default_longest,
    drawing,
    edge_of,
    fitted,
    looking_along,
    looking_from,
    moved,
    picked,
    turned,
    turned_about,
    view_angles,
    view_axes,
    zoomed,
)
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit

_RED = (1.0, 0.0, 0.0)
_BLUE = (0.0, 0.0, 1.0)
_CUBE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
_BOX = ((12.0, 0.0, 0.0), (0.0, 12.0, 0.0), (0.0, 0.0, 12.0))
_SKEWED = ((4.0, 0.0, 0.0), (-2.0, 3.4, 0.0), (1.0, 0.5, 6.0))


def _atom(symbol, position, *, opacity=1.0, radius=0.5, **kwargs) -> PhotoAtom:
    return photo_atom(symbol, position, _RED, radius, opacity, **kwargs)


def _on_page(camera: PhotoCamera, point) -> np.ndarray:
    """Where ``point`` is drawn, in mm right of and above the page's centre."""

    offset = np.asarray(point, dtype=float) - np.asarray(camera.focus)
    return camera.mm_per_ang * np.array([offset @ axis for axis in view_axes(camera)])


def _joined(drawn) -> list[tuple[int, int]]:
    return [(bond.first, bond.second) for bond in drawn.bonds]


_WATER = PhotoScene(
    (
        _atom("", (1.5, 1.0, 1.0)),
        _atom("O", (1.0, 1.0, 1.0), radius=0.6),
        _atom("H", (1.96, 1.0, 1.0), radius=0.3),
        _atom("H", (1.0, 1.0, 1.96), radius=0.3, opacity=0.4),
        _atom("O", (4.5, 4.5, 4.5), radius=0.6),
    ),
    _BOX,
)
_BONDED = PhotoEdits(show_bonds=True)


def test_atoms_in_reach_bond_once_and_markers_do_not() -> None:
    drawn = drawing(_WATER, _BONDED)

    assert _joined(drawn) == [(1, 2), (1, 3)]
    # A bond is as faint as the fainter of its atoms, and as thick as the smaller allows.
    assert [bond.opacity for bond in drawn.bonds] == [1.0, 0.4]
    assert drawn.bonds[0].radius == pytest.approx(0.06)
    assert drawing(_WATER, PhotoEdits()).bonds == ()


@pytest.mark.parametrize("atoms", [(), (_atom("O", (0.0, 0.0, 0.0)),)])
def test_fewer_than_two_atoms_have_no_bonds(atoms) -> None:
    assert drawing(PhotoScene(atoms, _CUBE), _BONDED).bonds == ()


def test_an_atoms_own_style_goes_before_its_groups_part_by_part() -> None:
    first, second = _WATER.atoms[2], _WATER.atoms[3]
    edits = PhotoEdits(
        groups={"H": AtomStyle(radius=0.5, color=_BLUE)},
        atoms={first.key: AtomStyle(radius=0.8), second.key: AtomStyle(opacity=0.9)},
    )

    atoms = drawing(_WATER, edits).atoms

    assert (atoms[2].radius, atoms[2].color, atoms[2].opacity) == (0.8, _BLUE, 1.0)
    assert (atoms[3].radius, atoms[3].color, atoms[3].opacity) == (0.5, _BLUE, 0.9)
    assert atoms[1] == _WATER.atoms[1]


def test_bond_styles_set_the_radius_colour_and_longest_length_of_a_pair() -> None:
    style = BondStyle(radius=0.2, color=_BLUE, longest=1.4)
    drawn = drawing(_WATER, replace(_BONDED, bonds={("H", "H"): style}))

    # 1.36 Å between the two H, over their covalent reach; O–H keeps its defaults.
    assert _joined(drawn) == [(1, 2), (1, 3), (2, 3)]
    bond = drawn.bonds[2]
    assert (bond.radius, bond.first_color, bond.second_color) == (0.2, _BLUE, _BLUE)
    assert drawn.bonds[0].first_color == _RED

    shorter = {("H", "O"): BondStyle(longest=0.9)}
    assert _joined(drawing(_WATER, replace(_BONDED, bonds=shorter))) == []

    hidden = {("H", "H"): style, ("H", "O"): BondStyle(shown=False)}
    assert _joined(drawing(_WATER, replace(_BONDED, bonds=hidden))) == [(2, 3)]


@pytest.mark.parametrize("across", ["stop", "neighbours", "molecules"])
def test_bonds_not_shown_still_bring_in_atoms_across_the_boundary(across) -> None:
    ends = (_atom("O", (0.3, 2.0, 2.0)), _atom("H", (3.6, 2.0, 2.0)))
    edits = replace(_BONDED, across=across)
    shown = drawing(PhotoScene(ends, _CUBE), edits)
    hidden = drawing(
        PhotoScene(ends, _CUBE), replace(edits, bonds={("H", "O"): BondStyle(shown=False)})
    )
    assert bool(shown.bonds) == (across != "stop")
    assert (hidden.atoms, hidden.bonds) == (shown.atoms, ())


def test_hidden_atoms_take_their_bonds_with_them() -> None:
    oxygen, hydrogen, other = (_WATER.atoms[row].key for row in (1, 2, 3))

    drawn = drawing(_WATER, replace(_BONDED, hidden_atoms=frozenset({hydrogen})))
    assert hydrogen not in {atom.key for atom in drawn.atoms}
    assert _joined(drawn) == [(1, 2)]

    drawn = drawing(_WATER, replace(_BONDED, hidden_bonds=frozenset({pair_of(other, oxygen)})))
    assert (len(drawn.atoms), _joined(drawn)) == (5, [(1, 2)])


def test_the_groups_that_bond_are_listed_first_with_their_reach() -> None:
    assert bonded_groups(_WATER) == [("H", "O"), ("O", "O"), ("H", "H")]
    # 1.15 × (0.31 + 0.66).
    assert default_longest(_WATER, ("H", "O")) == pytest.approx(1.1155)


def test_what_is_picked_is_what_is_drawn_frontmost() -> None:
    near = _atom("O", (2.0, 2.0, 3.0), radius=0.5)
    far = _atom("O", (2.0, 2.0, 1.0), radius=0.8)
    side = _atom("O", (3.8, 2.0, 1.0), radius=0.3)
    bond = PhotoBond(1, 2, 0.05, _RED, _RED, 1.0)
    drawn = PhotoDrawing((near, far, side), (bond,), _CUBE)
    camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (2.0, 2.0, 0.0), 10.0)

    def pick(right, up, drawn=drawn, slack=1.0):
        return picked(drawn, camera, right, up, slack)

    assert pick(0.0, 0.0) == near
    assert pick(6.0, 0.0) == far
    assert pick(12.0, 0.9) == bond
    assert pick(12.0, 0.9, slack=0.0) is None
    assert pick(25.0, 0.0) is None
    assert pick(0.0, 0.0, replace(drawn, atoms=(near, replace(far, on_top=True), side))) == (
        replace(far, on_top=True)
    )
    assert pick(0.0, 0.0, PhotoDrawing((), (), _CUBE)) is None


def test_bonds_exactly_as_long_as_the_limit() -> None:
    # 5.7 − 3.8 comes out just over 1.9, and all four bonds are drawn all the same.
    chain = PhotoScene(
        tuple(
            _atom("Fe" if row % 2 == 0 else "O", (x, 2.0, 2.0))
            for row, x in enumerate((1.9, 3.8, 5.7, 7.6, 9.5))
        ),
        _BOX,
    )
    edits = replace(_BONDED, bonds={("Fe", "O"): BondStyle(longest=1.9)})
    assert len(drawing(chain, edits).bonds) == 4

    # Atoms just past their covalent reach do not bond, as in the structure viewer.
    pair = PhotoScene((_atom("O", (2.0, 2.0, 2.0)), _atom("O", (2.0, 2.0, 3.5180001))), _BOX)
    assert drawing(pair, _BONDED).bonds == ()


def test_picking_goes_by_the_shapes_drawn() -> None:
    camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 10.0)
    diamond = _atom("", (0.0, 0.0, 0.0), radius=0.34, shape="diamond")
    drawn = PhotoDrawing((diamond,), (), _CUBE)
    assert picked(drawn, camera, 1.6, 1.6, 0.0) == diamond
    assert picked(drawn, camera, 3.3, 0.0, 0.0) == diamond
    assert picked(drawn, camera, 2.0, 2.0, 0.0) is None
    tilted = looking_from((1.0, 1.0, 1.0), (0.0, 0.0, 1.0))
    # Face on, a diamond is a hexagon with its corners at √(2/3) of its radius.
    assert picked(drawn, replace(tilted, mm_per_ang=10.0), 0.0, 2.7, 0.0) == diamond
    assert picked(drawn, replace(tilted, mm_per_ang=10.0), 0.0, 2.9, 0.0) is None

    # A bond thicker than its atoms starts inside their surfaces, not at their centres.
    ends = (_atom("O", (0.0, 0.0, 0.0), radius=0.2), _atom("O", (2.0, 0.0, 0.0), radius=0.2))
    bond = PhotoBond(0, 1, 0.3, _RED, _RED, 1.0)
    drawn = PhotoDrawing(ends, (bond,), _CUBE)
    assert picked(drawn, camera, 0.0, 0.0, 1.0) == ends[0]
    assert picked(drawn, camera, 2.5, 2.5, 0.0) == bond

    # A steep bond is picked where it shows, however far around it still counts.
    ends = (_atom("O", (0.0, 0.0, 0.0), radius=0.2), _atom("O", (0.8, 0.0, 1.9), radius=0.2))
    bond = replace(bond, radius=0.15)
    drawn = PhotoDrawing(ends, (bond,), _CUBE)
    for slack in (0.0, 4.0):
        assert picked(drawn, camera, 4.0, 0.0, slack) == bond


def test_a_fitted_figure_has_room_for_bonds_thicker_than_their_atoms() -> None:
    ends = (_atom("O", (0.0, 0.0, 0.0), radius=0.2), _atom("O", (0.2, 0.0, 1.9), radius=0.2))
    bond = PhotoBond(0, 1, 0.3, _RED, _RED, 1.0)
    drawn = PhotoDrawing(ends, (bond,), _CUBE, show_cell=False)
    camera = fitted(looking_from((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)), drawn, 86.0, 70.0)
    assert 2 * 0.3 * camera.mm_per_ang < 70.0


@pytest.mark.parametrize("cell", [_CUBE, _SKEWED])
@pytest.mark.parametrize(("axis", "up"), [(0, 2), (1, 2), (2, 0)])
def test_looking_along_a_lattice_vector_points_it_at_the_reader(cell, axis, up) -> None:
    camera = looking_along(PhotoScene((), cell), axis)

    assert _on_page(camera, cell[axis]) == pytest.approx([0.0, 0.0], abs=1e-12)
    right, upwards = _on_page(camera, cell[up])
    assert right == pytest.approx(0.0, abs=1e-12)
    assert upwards > 0.0


def test_the_view_axes_are_right_handed_towards_the_reader() -> None:
    camera = looking_from((0.0, 0.0, 2.0), (0.3, 5.0, 1.0))

    right, up = view_axes(camera)
    assert np.cross(right, up) == pytest.approx(camera.direction)
    assert right @ up == pytest.approx(0.0)


@pytest.mark.parametrize("cell", [_CUBE, _SKEWED])
def test_a_fitted_structure_is_whole_centred_and_fills_the_tighter_side(cell) -> None:
    atom = _atom("Fe", (5.0, -1.0, 2.0), radius=1.2)
    scene = PhotoDrawing((atom,), (), cell)
    camera = fitted(looking_from((1.0, 0.7, 0.4), (0.0, 0.0, 1.0)), scene, 86.0, 60.0)

    corners = np.array(list(np.ndindex(2, 2, 2)), dtype=float) @ np.asarray(cell)
    drawn = np.array([_on_page(camera, corner) for corner in corners])
    centre, radius = _on_page(camera, atom.position), atom.radius * camera.mm_per_ang
    low = np.minimum(drawn.min(axis=0), centre - radius)
    high = np.maximum(drawn.max(axis=0), centre + radius)
    assert low + high == pytest.approx([0.0, 0.0], abs=1e-9)
    assert max((high - low) / [86.0, 60.0]) == pytest.approx(0.92)


def test_a_hidden_cell_does_not_take_room_on_the_page() -> None:
    scene = PhotoDrawing((_atom("Fe", (1.0, 1.0, 1.0)),), (), _CUBE, show_cell=False)

    camera = fitted(looking_from((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)), scene, 50.0, 50.0)

    assert camera.focus == pytest.approx((1.0, 1.0, 1.0))
    assert camera.mm_per_ang == pytest.approx(0.92 * 50.0 / 1.0)


def test_turning_carries_the_near_side_with_the_mouse() -> None:
    camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    near = (0.0, 0.0, 1.0)

    assert _on_page(turned(camera, 30.0, 0.0), near) == pytest.approx([0.5, 0.0])
    assert _on_page(turned(camera, 0.0, 30.0), near) == pytest.approx([0.0, 0.5])
    # A drag up past the pole keeps going instead of stopping or flipping.
    over = camera
    for _ in range(36):
        over = turned(over, 0.0, 10.0)
    assert over.direction == pytest.approx(camera.direction)
    assert over.up == pytest.approx(camera.up)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_turn_about_an_axis_of_the_structure_leaves_that_axis_in_place(axis) -> None:
    camera = replace(looking_from((1.0, 0.7, 0.4), (0.0, 0.0, 1.0)), focus=(1.0, 2.0, 3.0))
    ends = np.asarray(camera.focus) + np.eye(3)
    along, second, third = ends[axis], ends[(axis + 1) % 3], ends[(axis + 2) % 3]

    after = turned_about(camera, axis, 90.0)

    # Anticlockwise from the axis's tip carries x to y, y to z and z to x.
    assert _on_page(after, along) == pytest.approx(_on_page(camera, along))
    assert _on_page(after, second) == pytest.approx(_on_page(camera, third))
    assert _on_page(after, third) == pytest.approx(-_on_page(camera, second))
    assert (after.focus, after.mm_per_ang) == (camera.focus, camera.mm_per_ang)


def test_a_turn_about_x_adds_to_the_x_angle_alone() -> None:
    before = at_angles(
        PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 1.0), (10, 20, 30)
    )
    assert view_angles(turned_about(before, 0, 5.0)) == pytest.approx((15.0, 20.0, 30.0))


@pytest.mark.parametrize(
    ("angles", "shown"),
    [
        ((10.0, 20.0, 30.0), (10.0, 20.0, 30.0)),
        ((-170.0, -80.0, 100.0), (-170.0, -80.0, 100.0)),
        # Past 90 in y, the same view has another set of angles.
        ((10.0, 120.0, 20.0), (-170.0, 60.0, -160.0)),
        # Looking along x, only the sum or difference of x and z counts.
        ((10.0, -90.0, -90.0), (0.0, -90.0, -80.0)),
        ((10.0, 90.0, 30.0), (0.0, 90.0, 20.0)),
    ],
)
def test_the_angles_are_those_of_ase_and_read_back_from_the_view(angles, shown) -> None:
    before = PhotoCamera((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 2.0, 3.0), 7.0)

    camera = at_angles(before, angles)

    x, y, z = angles
    axes = np.column_stack([*view_axes(camera), camera.direction])
    assert axes == pytest.approx(rotate(f"{x}x,{y}y,{z}z"))
    assert (camera.focus, camera.mm_per_ang) == (before.focus, before.mm_per_ang)
    assert view_angles(camera) == pytest.approx(shown)


def test_moving_and_zooming_follow_the_page() -> None:
    camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), 10.0)
    point = (2.0, 3.0, 0.5)
    before = _on_page(camera, point)

    assert _on_page(moved(camera, 4.0, -2.0), point) == pytest.approx(before + [4.0, -2.0])

    closer = zoomed(camera, 1.5, *before)
    assert closer.mm_per_ang == pytest.approx(15.0)
    assert _on_page(closer, point) == pytest.approx(before)


@pytest.mark.parametrize("direction", [(0.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.3, -0.5, 0.8)])
def test_an_outline_is_where_a_click_starts_to_miss(direction) -> None:
    diamond = photo_atom("", (0.0, 0.0, 0.0), radius=2.0, shape="diamond")
    drawn = PhotoDrawing((diamond,), (), _CUBE)
    camera = replace(
        looking_from(direction, (0.1, 1.0, 0.2)), focus=(0.0, 0.0, 0.0), mm_per_ang=1.0
    )
    for angle in np.radians(range(0, 360, 25)):
        right, up = np.cos(angle), np.sin(angle)
        edge = edge_of(diamond, camera, 3.0 * right, 3.0 * up)
        inside, outside = 0.999 * edge, 1.001 * edge
        assert picked(drawn, camera, inside * right, inside * up, 0.0) is diamond
        assert picked(drawn, camera, outside * right, outside * up, 0.0) is None
    ball = photo_atom("", (0.0, 0.0, 0.0), radius=2.0)
    assert edge_of(ball, camera, 1.0, 1.0) == 2.0
