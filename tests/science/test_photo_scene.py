"""The bonds and the view of a Photo mode figure."""

from __future__ import annotations

import numpy as np
import pytest

from mufinder.domain.photos import PhotoAtom, PhotoCamera, PhotoScene
from mufinder.science.photo_scene import (
    bonded_pairs,
    fitted,
    looking_along,
    looking_from,
    moved,
    turned,
    view_axes,
    zoomed,
)

pytestmark = pytest.mark.unit

_CUBE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
_SKEWED = ((4.0, 0.0, 0.0), (-2.0, 3.4, 0.0), (1.0, 0.5, 6.0))


def _atom(symbol, position, *, opacity=1.0, radius=0.5) -> PhotoAtom:
    return PhotoAtom(symbol, position, (1.0, 0.0, 0.0), radius, opacity)


def _on_page(camera: PhotoCamera, point) -> np.ndarray:
    """Where ``point`` is drawn, in mm right of and above the page's centre."""

    offset = np.asarray(point, dtype=float) - np.asarray(camera.focus)
    return camera.mm_per_ang * np.array([offset @ axis for axis in view_axes(camera)])


def test_atoms_in_reach_bond_once_and_markers_and_faint_atoms_do_not() -> None:
    scene = PhotoScene(
        (
            _atom("", (0.5, 0.0, 0.0)),
            _atom("O", (0.0, 0.0, 0.0)),
            _atom("H", (0.96, 0.0, 0.0)),
            _atom("H", (0.0, 0.96, 0.0), opacity=0.3),
            _atom("H", (0.0, 0.0, 0.96)),
            _atom("O", (3.5, 3.5, 3.5)),
        ),
        _CUBE,
    )

    assert bonded_pairs(scene).tolist() == [[1, 2], [1, 4]]


@pytest.mark.parametrize("atoms", [(), (_atom("O", (0.0, 0.0, 0.0)),)])
def test_fewer_than_two_atoms_have_no_bonds(atoms) -> None:
    assert bonded_pairs(PhotoScene(atoms, _CUBE)).shape == (0, 2)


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
    scene = PhotoScene((atom,), cell)
    camera = fitted(looking_from((1.0, 0.7, 0.4), (0.0, 0.0, 1.0)), scene, 86.0, 60.0)

    corners = np.array(list(np.ndindex(2, 2, 2)), dtype=float) @ np.asarray(cell)
    drawn = np.array([_on_page(camera, corner) for corner in corners])
    centre, radius = _on_page(camera, atom.position), atom.radius * camera.mm_per_ang
    low = np.minimum(drawn.min(axis=0), centre - radius)
    high = np.maximum(drawn.max(axis=0), centre + radius)
    assert low + high == pytest.approx([0.0, 0.0], abs=1e-9)
    assert max((high - low) / [86.0, 60.0]) == pytest.approx(0.92)


def test_a_hidden_cell_does_not_take_room_on_the_page() -> None:
    scene = PhotoScene((_atom("Fe", (1.0, 1.0, 1.0)),), _CUBE, show_cell=False)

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


def test_moving_and_zooming_follow_the_page() -> None:
    camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), 10.0)
    point = (2.0, 3.0, 0.5)
    before = _on_page(camera, point)

    assert _on_page(moved(camera, 4.0, -2.0), point) == pytest.approx(before + [4.0, -2.0])

    closer = zoomed(camera, 1.5, *before)
    assert closer.mm_per_ang == pytest.approx(15.0)
    assert _on_page(closer, point) == pytest.approx(before)
