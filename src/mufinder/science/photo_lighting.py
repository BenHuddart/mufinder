"""How a Photo mode figure is lit: its lamps, its surfaces and the shade between atoms.

Directions are those of the page: right, up, and out of it towards the reader.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from mufinder.domain.photos import LightingStyle, PhotoLighting, Vector

#: How far from an atom's centre its contact shade ends, in radii of the atom.
_CONTACT_REACH = 3.0
#: The most points shaded at once.
_CHUNK_POINTS = 1_000_000


@dataclass(frozen=True, slots=True)
class _Rig:
    """What a style has besides the parts of ``PhotoLighting``.

    ``level`` is how bright a surface facing the main lamp is. The lamp that ``fill``s the
    shade and the one behind that lights the ``rim`` are as strong as this share of it.
    """

    level: float = 1.0
    fill: float = 0.0
    rim: float = 0.0
    highlight_power: float = 34.0


_RIGS: dict[LightingStyle, _Rig] = {
    "matt": _Rig(level=0.8764),
    "glossy": _Rig(level=0.891, highlight_power=40.0),
    "soft": _Rig(fill=0.25),
    "studio": _Rig(fill=0.28, rim=0.35),
    "dramatic": _Rig(rim=0.12, highlight_power=22.0),
}
_FILL_DEPTH = 0.8
_RIM: Vector = (0.539, 0.647, -0.539)


class Lamp(NamedTuple):
    """A lamp far away in ``direction``, a unit vector."""

    direction: Vector
    intensity: float


class Finish(NamedTuple):
    """The shares of light a surface gives back, as Phong's model has them."""

    ambient: float
    diffuse: float
    specular: float
    specular_power: float


def lamps(lighting: PhotoLighting) -> tuple[Lamp, ...]:
    """The lamps that light the figure, the main one first."""

    rig = _RIGS[lighting.style]
    x, y = lighting.light
    found = [Lamp((x, y, math.sqrt(max(0.0, 1.0 - x * x - y * y))), 1.0)]
    if rig.fill:
        # From the other side, and nearly level.
        fill = np.array([-x, -0.3 * y, _FILL_DEPTH])
        right, up, out = (float(part) for part in fill / np.linalg.norm(fill))
        found.append(Lamp((right, up, out), rig.fill))
    if rig.rim:
        found.append(Lamp(_RIM, rig.rim))
    return tuple(found)


def finish(lighting: PhotoLighting) -> Finish:
    """How the figure's surfaces give the light back."""

    rig = _RIGS[lighting.style]
    return Finish(
        ambient=rig.level * (1.0 - lighting.shadows),
        diffuse=rig.level * lighting.shadows,
        specular=lighting.highlights,
        specular_power=rig.highlight_power,
    )


def brightness(lighting: PhotoLighting, normal: Vector) -> float:
    """The share of its colour that a surface facing ``normal`` shows, highlights aside."""

    surface = finish(lighting)
    lit = sum(
        lamp.intensity * max(0.0, float(np.dot(lamp.direction, normal))) for lamp in lamps(lighting)
    )
    return min(1.0, surface.ambient + surface.diffuse * lit)


def contact_shades(
    points: np.ndarray,
    normals: np.ndarray,
    block: int,
    centres: np.ndarray,
    radii: np.ndarray,
    opacities: np.ndarray,
    strength: float,
) -> np.ndarray:
    """The share of its colour each of ``points`` keeps beside the spheres near it.

    A sphere takes more the nearer it is and the more a point faces it, and none past
    ``_CONTACT_REACH`` radii. Each ``block`` of points in a row is one atom's or bond's, so
    what is near is looked for once for all of them.
    """

    blocks = np.asarray(points, dtype=np.float32).reshape(-1, block, 3)
    facing = np.asarray(normals, dtype=np.float32).reshape(blocks.shape)
    shades = np.ones(blocks.shape[:2], dtype=np.float32)
    if not len(centres) or not len(blocks):
        return shades.ravel()
    middles = blocks.mean(axis=1)
    sizes = np.linalg.norm(blocks - middles[:, None], axis=2).max(axis=1)
    near = cKDTree(middles).query_ball_point(centres, _CONTACT_REACH * radii + sizes.max())
    spheres = np.repeat(np.arange(len(centres)), [len(rows) for rows in near])
    rows = np.concatenate([np.asarray(found, dtype=int) for found in near])
    apart = np.linalg.norm(middles[rows] - centres[spheres], axis=1)
    # An atom does not shade itself, nor what is out of its reach.
    kept = (apart > 1e-3) & (apart < _CONTACT_REACH * radii[spheres] + sizes[rows])
    order = np.argsort(rows[kept], kind="stable")
    rows, spheres = rows[kept][order], spheres[kept][order]
    step = max(1, _CHUNK_POINTS // block)
    for start in range(0, len(rows), step):
        row, sphere = rows[start : start + step], spheres[start : start + step]
        toward = centres[sphere].astype(np.float32)[:, None] - blocks[row]
        square = np.einsum("ijk,ijk->ij", toward, toward)
        faced = np.einsum("ijk,ijk->ij", toward, facing[row])
        faced = np.maximum(faced, 0.0) / np.sqrt(np.maximum(square, 1e-12))
        # In radii squared; a point inside a sphere is as dark as one on it.
        away = np.maximum(square / (radii[sphere].astype(np.float32)[:, None] ** 2), 1.0)
        ends = 1.0 / _CONTACT_REACH**2
        close = np.maximum(1.0 / away - ends, 0.0) / (1.0 - ends)
        taken = strength * opacities[sphere].astype(np.float32)[:, None] * faced * close
        first = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        shades[row[first]] *= np.multiply.reduceat(1.0 - taken, first, axis=0)
    return shades.ravel()
