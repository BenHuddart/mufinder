"""How a Photo mode figure is lit, without drawing it."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mufinder.domain.photos import LIGHTING_STYLES
from mufinder.science.photo_lighting import brightness, contact_shades, finish, lamps

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("style", LIGHTING_STYLES)
def test_a_style_has_unit_lamps_and_lights_the_side_they_are_on(style) -> None:
    lighting = replace(LIGHTING_STYLES[style], light=(-0.6, 0.0))
    assert [np.linalg.norm(lamp.direction) for lamp in lamps(lighting)] == pytest.approx(
        [1.0] * len(lamps(lighting)), abs=1e-3
    )
    assert lamps(lighting)[0].direction == pytest.approx((-0.6, 0.0, 0.8))
    assert brightness(lighting, (-0.6, 0.0, 0.8)) > brightness(lighting, (0.8, 0.0, 0.6))


def test_shadows_darken_the_far_side_and_not_the_near_one() -> None:
    light, dark = (replace(LIGHTING_STYLES["matt"], shadows=part) for part in (0.2, 0.9))
    near = lamps(light)[0].direction
    far = tuple(-part for part in near)
    assert brightness(dark, near) == pytest.approx(brightness(light, near), abs=1e-6)
    assert brightness(dark, far) < 0.2 < brightness(light, far)


def test_matt_and_glossy_reflect_what_photos_saved_in_them_were_drawn_with() -> None:
    # An ambient and a diffuse share, the latter under a lamp of 0.62, and the highlight.
    for style, expected in (("matt", (0.74, 0.22, 0.0)), ("glossy", (0.55, 0.55, 0.6))):
        surface = finish(LIGHTING_STYLES[style])
        ambient, diffuse, specular = expected
        assert surface[:3] == pytest.approx((ambient, 0.62 * diffuse, 0.62 * specular), abs=1e-3)


def _shades(points, normals, centres, strength=1.0, opacity=1.0, block=1) -> np.ndarray:
    count = len(centres)
    return contact_shades(
        np.array(points, dtype=float),
        np.array(normals, dtype=float),
        block,
        np.array(centres, dtype=float).reshape(-1, 3),
        np.ones(count),
        np.full(count, opacity),
        strength,
    )


def test_a_sphere_darkens_what_faces_it_the_more_the_nearer_it_is() -> None:
    points = [(x, 0.0, 0.0) for x in (1.0, 1.5, 2.0, 2.9, 3.1)]
    toward = _shades(points, [(-1.0, 0.0, 0.0)] * 5, [(0.0, 0.0, 0.0)])
    assert toward[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(toward[:4]) > 0)
    assert toward[3] > 0.95 and toward[4] == 1.0
    assert _shades(points, [(1.0, 0.0, 0.0)] * 5, [(0.0, 0.0, 0.0)]) == pytest.approx(1.0)


def test_a_surface_across_the_line_to_a_sphere_sees_some_of_it() -> None:
    # As a bond's does, whose axis goes through the atom.
    points = [(x, 0.0, 0.0) for x in (1.0, 1.5, 3.1)]
    beside = _shades(points, [(0.0, 1.0, 0.0)] * 3, [(0.0, 0.0, 0.0)])
    assert beside[0] == pytest.approx(0.5)
    assert 0.5 < beside[1] < 0.9 and beside[2] == 1.0


def test_shades_of_several_spheres_multiply_and_follow_strength_and_opacity() -> None:
    # Two blocks of two points: only the first is near the spheres.
    points = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.1), (50.0, 0.0, 0.0), (50.0, 0.0, 0.1)]
    up = [(0.0, 0.0, 1.0)] * 4
    one = _shades(points, up, [(0.0, 0.0, 2.0)], block=2)
    two = _shades(points, up, [(0.0, 0.0, 2.0), (0.0, 0.0, 2.0)], block=2)
    assert two == pytest.approx(one**2)
    assert one[0] < 1.0 and list(one[2:]) == [1.0, 1.0]
    for half in ({"strength": 0.5}, {"opacity": 0.5}):
        assert _shades(points, up, [(0.0, 0.0, 2.0)], block=2, **half) == pytest.approx(
            0.5 * (1.0 + one)
        )
    assert list(_shades(points, up, [], block=2)) == [1.0] * 4
