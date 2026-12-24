"""The meshes the structure viewer draws: spheres, bond tubes and spin arrows."""

from __future__ import annotations

import numpy as np
import pytest

from mufinder.app.structure_meshes import (
    build_pyvista_atom_glyph_mesh,
    build_pyvista_bond_tube_mesh,
    build_pyvista_sphere_mesh,
    build_pyvista_spin_arrow_mesh,
    spin_arrow_layout,
)

_UP = (31, 120, 180)
_DOWN = (215, 48, 31)
_ARROW_POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, 0.0], [3.0, 3.0, 3.0]]
)
_ARROW_RADII = np.array([0.6, 0.45, 0.5, 0.7, 0.4])
# Vector moments: up, down along -y, mostly -x, none, and a tiny one that keeps the minimum length.
_ARROW_MOMENTS = np.array(
    [[0.0, 0.0, 1.2], [0.0, -0.8, 0.0], [-2.0, 0.5, -1.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]
)


def test_spin_arrows_point_along_their_moments_with_length_set_by_moment_and_radius() -> None:
    pv = pytest.importorskip("pyvista")

    layout = spin_arrow_layout(_ARROW_POSITIONS, _ARROW_RADII, _ARROW_MOMENTS)
    mesh = build_pyvista_spin_arrow_mesh(pv, layout, up_rgb=_UP, down_rgb=_DOWN)

    assert layout.rows.tolist() == [0, 1, 2, 4]
    blocks = np.asarray(mesh.points, dtype=float).reshape(4, -1, 3)
    colours = np.asarray(mesh.point_data["spin_rgba"]).reshape(4, -1, 4)
    for block, block_colours, row in zip(blocks, colours, layout.rows):
        moment = _ARROW_MOMENTS[row]
        direction = moment / np.linalg.norm(moment)
        along = (block - _ARROW_POSITIONS[row]) @ direction
        across = block - _ARROW_POSITIONS[row] - np.outer(along, direction)
        expected_length = max(0.3, 0.85 * np.linalg.norm(moment)) + 0.4 * _ARROW_RADII[row]
        # Centred on its atom, along the moment, tip at the far end.
        assert along.min() == pytest.approx(-0.5 * expected_length)
        assert along.max() == pytest.approx(0.5 * expected_length)
        tip = block[np.argmax(along)]
        assert np.allclose(tip, _ARROW_POSITIONS[row] + 0.5 * expected_length * direction)
        assert np.linalg.norm(across, axis=1).max() == pytest.approx(
            max(0.12, 0.2 * _ARROW_RADII[row])
        )
        # The up colour when the moment's z component is not negative, the down colour otherwise.
        expected_rgb = _UP if moment[2] >= 0.0 else _DOWN
        assert np.all(block_colours[:, :3] == expected_rgb)
        assert set(block_colours[:, 3].tolist()) == {224, 230}


def test_spin_arrow_mesh_is_the_cylinders_and_cones_pyvista_draws() -> None:
    pv = pytest.importorskip("pyvista")
    layout = spin_arrow_layout(_ARROW_POSITIONS, _ARROW_RADII, _ARROW_MOMENTS)

    mesh = build_pyvista_spin_arrow_mesh(pv, layout, up_rgb=_UP, down_rgb=_DOWN)

    blocks = np.asarray(mesh.points, dtype=float).reshape(len(layout.rows), -1, 3)
    for index, block in enumerate(blocks):
        direction = tuple(layout.directions[index])
        shaft = pv.Cylinder(
            center=tuple(0.5 * (layout.tails[index] + layout.shaft_ends[index])),
            direction=direction,
            radius=float(layout.shaft_radii[index]),
            height=float(np.linalg.norm(layout.shaft_ends[index] - layout.tails[index])),
            resolution=18,
        )
        head = pv.Cone(
            center=tuple(0.5 * (layout.shaft_ends[index] + layout.tips[index])),
            direction=direction,
            height=float(np.linalg.norm(layout.tips[index] - layout.shaft_ends[index])),
            radius=float(layout.head_radii[index]),
            resolution=18,
        )
        assert np.allclose(block, np.vstack([shaft.points, head.points]), atol=1e-5)
    assert mesh.n_cells == len(blocks) * (shaft.n_cells + head.n_cells)


def test_spin_arrow_mesh_is_none_without_a_moment() -> None:
    pv = pytest.importorskip("pyvista")

    layout = spin_arrow_layout(_ARROW_POSITIONS[:1], _ARROW_RADII[:1], np.zeros(1))

    assert layout.rows.size == 0
    assert build_pyvista_spin_arrow_mesh(pv, layout, up_rgb=_UP, down_rgb=_DOWN) is None


def test_build_pyvista_sphere_mesh_returns_centered_sphere_mesh() -> None:
    pv = pytest.importorskip("pyvista")

    mesh = build_pyvista_sphere_mesh(pv, radius=1.2, center=(1.0, 2.0, 3.0), resolution=16)

    assert mesh.n_points == 16 * (16 - 2) + 2
    assert mesh.n_cells > 0
    bounds = np.asarray(mesh.bounds, dtype=float).reshape(3, 2)
    assert np.allclose(np.mean(bounds, axis=1), [1.0, 2.0, 3.0], atol=0.02)


def test_build_pyvista_atom_glyph_mesh_carries_color_and_scale_arrays() -> None:
    pv = pytest.importorskip("pyvista")

    glyphs = build_pyvista_atom_glyph_mesh(
        pv,
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float),
        radii=np.array([0.5, 0.8], dtype=float),
        colors=np.array([[1.0, 0.0, 0.0], [0.2, 0.8, 0.1]], dtype=float),
        resolution=20,
    )

    assert glyphs.n_points == 2 * (20 * (20 - 2) + 2)
    assert glyphs.n_cells > 0
    assert "atom_rgb" in glyphs.array_names
    assert glyphs["atom_rgb"].shape[1] == 3
    assert "glyph_radius" in glyphs.array_names


def test_build_pyvista_bond_tube_mesh_draws_each_bond_as_one_two_coloured_tube() -> None:
    pv = pytest.importorskip("pyvista")
    red, green, blue = np.eye(3)
    origin, corner = np.zeros(3), np.array([1.0, 0.0, 0.0])

    bond_mesh = build_pyvista_bond_tube_mesh(
        pv,
        starts=np.array([origin, corner]),
        midpoints=np.array([[0.5, 0.0, 0.0], [1.0, 0.5, 0.0]]),
        ends=np.array([corner, [1.0, 1.0, 0.0]]),
        start_colors=np.array([red, green]),
        end_colors=np.array([green, blue]),
        radii=np.array([0.1, 0.2]),
    )

    assert bond_mesh is not None
    points = np.asarray(bond_mesh.points)
    rgb = np.asarray(bond_mesh.point_data["rgb"])
    # Each tube keeps its own radius, and each half its own colour.
    first_tube = points[:, 0] < 0.75
    assert np.max(np.hypot(points[first_tube, 1], points[first_tube, 2])) == pytest.approx(0.1)
    assert (rgb[first_tube & (points[:, 0] < 0.49)] == [255, 0, 0]).all()
    assert (rgb[first_tube & (points[:, 0] > 0.51)] == [0, 255, 0]).all()
    second_tube = points[:, 1] > 0.25
    assert np.max(np.hypot(points[second_tube, 0] - 1.0, points[second_tube, 2])) == pytest.approx(
        0.2
    )
    assert (rgb[second_tube & (points[:, 1] < 0.49)] == [0, 255, 0]).all()
    assert (rgb[second_tube & (points[:, 1] > 0.51)] == [0, 0, 255]).all()
    # One tube per bond: its two halves share their rings, so they meet without a seam.
    assert bond_mesh.n_points == 2 * 4 * 18


def test_build_pyvista_bond_tube_mesh_draws_nothing_for_bonds_too_short_to_tube() -> None:
    pv = pytest.importorskip("pyvista")

    for count in (0, 1):
        points = np.zeros((count, 3))
        assert (
            build_pyvista_bond_tube_mesh(
                pv,
                starts=points,
                midpoints=points,
                ends=points,
                start_colors=points,
                end_colors=points,
                radii=np.full(count, 0.1),
            )
            is None
        )
