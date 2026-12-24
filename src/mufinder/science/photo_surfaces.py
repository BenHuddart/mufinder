"""The isosurfaces of a Photo mode figure: triangles, over one cell of the crystal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import product
import math

import numpy as np

from mufinder.domain.photos import Boundary, PhotoEdits, PhotoScene, PhotoSurface, Vector

_POINT, _TRIANGLE = np.dtype("<f4"), np.dtype("<u4")


def surface_of(
    name: str, points: np.ndarray, triangles: np.ndarray, color: Vector, opacity: float
) -> PhotoSurface:
    """A surface of ``triangles``, rows of three rows of ``points``."""

    return PhotoSurface(
        name,
        color,
        opacity,
        np.asarray(points, dtype=_POINT).tobytes(),
        np.asarray(triangles, dtype=_TRIANGLE).tobytes(),
    )


def surface_arrays(surface: PhotoSurface) -> tuple[np.ndarray, np.ndarray]:
    """The points of ``surface`` and its triangles.

    Raises ``ValueError`` if they are not a surface: VTK would read past the end of one
    whose triangles have points that it lacks.
    """

    points = np.frombuffer(surface.points, _POINT).reshape(-1, 3)
    triangles = np.frombuffer(surface.triangles, _TRIANGLE).reshape(-1, 3)
    if not np.all(np.isfinite(points)) or triangles.max(initial=0) >= max(len(points), 1):
        raise ValueError("a surface is damaged")
    return points, triangles


def drawn_surfaces(scene: PhotoScene, edits: PhotoEdits) -> tuple[PhotoSurface, ...]:
    """The surfaces that show, as they are styled."""

    drawn = []
    for number, surface in enumerate(scene.surfaces):
        style = edits.surfaces.get(number)
        if style is None:
            drawn.append(surface)
        elif style.shown:
            drawn.append(
                replace(
                    surface,
                    color=style.color or surface.color,
                    opacity=surface.opacity if style.opacity is None else style.opacity,
                )
            )
    return tuple(drawn)


def in_cell(
    surface: PhotoSurface, before: Sequence[Vector], after: Sequence[Vector]
) -> PhotoSurface:
    """``surface`` at the same place of the cell ``after`` as it was of the one ``before``."""

    points, _triangles = surface_arrays(surface)
    places = points @ np.linalg.inv(np.asarray(before, dtype=float))
    return replace(surface, points=np.asarray(places @ np.asarray(after), dtype=_POINT).tobytes())


def cells_over(boundary: Boundary) -> np.ndarray:
    """The cells that ``boundary`` takes in some of, as rows of three whole numbers."""

    ranges = [
        range(math.floor(low), max(math.ceil(high), math.floor(low) + 1)) for low, high in boundary
    ]
    return np.array(list(product(*ranges)), dtype=float)


def triangles_over(scene: PhotoScene, boundary: Boundary) -> int:
    """How many triangles the scene's surfaces have when they repeat over ``boundary``."""

    of_a_cell = sum(
        len(surface.triangles) // (3 * _TRIANGLE.itemsize) for surface in scene.surfaces
    )
    return of_a_cell * len(cells_over(boundary)) if of_a_cell else 0


def boundary_corners(cell: Sequence[Vector], boundary: Boundary) -> np.ndarray:
    """The eight corners of what ``boundary`` shows, in Å."""

    return np.array([[a, b, c] for a in boundary[0] for b in boundary[1] for c in boundary[2]]) @ (
        np.asarray(cell, dtype=float)
    )
