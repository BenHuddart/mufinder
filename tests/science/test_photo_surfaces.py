"""The isosurfaces of a figure: their arrays, styles and place in the cell."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mufinder.domain.photos import PhotoEdits, PhotoScene, SurfaceStyle
from mufinder.science.photo_scene import drawing, extent_mm, looking_from
from mufinder.science.photo_surfaces import in_cell, surface_arrays
from tests.support.photo_fakes import photo_surface

pytestmark = pytest.mark.unit

_CUBE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
_BLUE = (0.0, 0.0, 1.0)


def test_a_surface_is_drawn_as_its_style_says() -> None:
    one, two = photo_surface("one"), photo_surface("two")
    scene = PhotoScene((), _CUBE, surfaces=(one, two))
    assert drawing(scene, PhotoEdits()).surfaces == (one, two)
    edits = PhotoEdits(
        surfaces={0: SurfaceStyle(shown=False), 1: SurfaceStyle(color=_BLUE, opacity=0.9)}
    )
    assert drawing(scene, edits).surfaces == (replace(two, color=_BLUE, opacity=0.9),)


@pytest.mark.parametrize(
    "damage",
    [
        {"points": b"1234"},
        {"points": np.full(9, np.nan, "<f4").tobytes()},
        {"triangles": np.array([0, 1, 9], "<u4").tobytes()},
        {"points": b""},
    ],
)
def test_a_surface_that_vtk_could_not_draw_is_refused(damage) -> None:
    with pytest.raises(ValueError):
        surface_arrays(replace(photo_surface(), **damage))


def test_a_surface_goes_along_with_a_new_cell() -> None:
    wide = ((8.0, 0.0, 0.0), *_CUBE[1:])
    before, _rows = surface_arrays(photo_surface())
    after, _rows = surface_arrays(in_cell(photo_surface(), _CUBE, wide))
    assert after == pytest.approx(before * [2.0, 1.0, 1.0])


def test_the_page_takes_in_all_that_a_surface_repeats_over() -> None:
    scene = PhotoScene((), _CUBE, surfaces=(photo_surface(),))
    camera = replace(looking_from((0, 0, 1), (0, 1, 0)), focus=(0.0, 0.0, 0.0), mm_per_ang=1.0)
    edits = PhotoEdits(boundary=((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)))
    (left, right), _up = extent_mm(camera, drawing(scene, edits))
    assert (left, right) == pytest.approx((0.0, 8.0), abs=0.2)
