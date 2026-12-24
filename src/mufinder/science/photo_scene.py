"""The geometry of a Photo mode figure: which atoms bond, and the view onto the page."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

from ase.data import atomic_numbers, covalent_radii
import numpy as np
from scipy.spatial import cKDTree

from mufinder.domain.photos import PhotoCamera, PhotoScene, Vector

#: Two atoms bond when they are closer than their covalent radii, scaled by this, reach.
BOND_REACH = 1.15
#: The share of the page a fitted structure fills along its tighter side.
_FIT_SHARE = 0.92
#: The closest an up vector may lie to the line of sight, as the cosine between them.
_MOST_ALIGNED_UP = 0.96


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _vector(values: np.ndarray) -> Vector:
    return (float(values[0]), float(values[1]), float(values[2]))


def bonded_pairs(scene: PhotoScene) -> np.ndarray:
    """The pairs of ``scene.atoms`` rows that bond where they are drawn, each pair once.

    Only atoms drawn solid bond: a marker has no element, and a faint atom is there for
    its position alone.
    """

    rows = np.array(
        [
            row
            for row, atom in enumerate(scene.atoms)
            if atom.symbol in atomic_numbers and atom.opacity >= 1.0
        ],
        dtype=int,
    )
    if len(rows) < 2:
        return np.empty((0, 2), dtype=int)
    positions = np.array([scene.atoms[row].position for row in rows])
    reach = BOND_REACH * covalent_radii[[atomic_numbers[scene.atoms[row].symbol] for row in rows]]
    pairs = cKDTree(positions).query_pairs(2.0 * float(reach.max()), output_type="ndarray")
    distances = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    bonded = pairs[distances < reach[pairs[:, 0]] + reach[pairs[:, 1]]]
    return rows[bonded[np.lexsort((bonded[:, 1], bonded[:, 0]))]]


def view_axes(camera: PhotoCamera) -> tuple[np.ndarray, np.ndarray]:
    """The unit vectors that point right and up on the page."""

    up = np.asarray(camera.up)
    return np.cross(up, np.asarray(camera.direction)), up


def looking_from(direction: Sequence[float], up: Sequence[float]) -> PhotoCamera:
    """A camera on the ``direction`` side with ``up`` as near upwards as it can be."""

    towards = _unit(np.asarray(direction, dtype=float))
    upwards = np.asarray(up, dtype=float)
    upwards = _unit(upwards - np.dot(upwards, towards) * towards)
    return PhotoCamera(_vector(towards), _vector(upwards), (0.0, 0.0, 0.0), 1.0)


def looking_along(scene: PhotoScene, axis: int) -> PhotoCamera:
    """A camera looking along lattice vector ``axis``, with another lattice vector upwards.

    ``c`` points up when looking along ``a`` or ``b``, and ``a`` when looking along ``c``,
    as in the structure viewer, unless the two vectors are nearly parallel.
    """

    vectors = [_unit(np.asarray(vector, dtype=float)) for vector in scene.cell]
    others = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]
    up = next(
        (
            vectors[other]
            for other in others
            if abs(float(np.dot(vectors[axis], vectors[other]))) < _MOST_ALIGNED_UP
        ),
        vectors[others[-1]],
    )
    return looking_from(vectors[axis], up)


def fitted(
    camera: PhotoCamera, scene: PhotoScene, width_mm: float, height_mm: float
) -> PhotoCamera:
    """``camera`` moved and zoomed so all of ``scene`` is centred on the page and fills it."""

    right, up = view_axes(camera)
    points = np.array([atom.position for atom in scene.atoms], dtype=float).reshape(-1, 3)
    radii = np.array([atom.radius for atom in scene.atoms], dtype=float)
    if scene.show_cell or not len(points):
        corners = np.array(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
        ) @ np.asarray(scene.cell, dtype=float)
        points = np.vstack([points, corners])
        radii = np.concatenate([radii, np.zeros(len(corners))])
    across = points @ np.column_stack([right, up])
    low = (across - radii[:, None]).min(axis=0)
    high = (across + radii[:, None]).max(axis=0)
    middle = 0.5 * (low + high)
    span = np.maximum(high - low, 1e-6)
    direction = np.asarray(camera.direction)
    # On the plane through the middle of the structure, so depth stays balanced about it.
    depth = 0.5 * float((points @ direction).min() + (points @ direction).max())
    return replace(
        camera,
        focus=_vector(middle[0] * right + middle[1] * up + depth * direction),
        mm_per_ang=_FIT_SHARE * float(min(width_mm / span[0], height_mm / span[1])),
    )


def turned(camera: PhotoCamera, right_deg: float, up_deg: float) -> PhotoCamera:
    """``camera`` after the structure is turned to the right and upwards about its focus."""

    right, up = view_axes(camera)
    direction = np.asarray(camera.direction)
    yaw, pitch = math.radians(-right_deg), math.radians(-up_deg)
    towards = direction * math.cos(yaw) + right * math.sin(yaw)
    towards_after = towards * math.cos(pitch) + up * math.sin(pitch)
    up_after = up * math.cos(pitch) - towards * math.sin(pitch)
    turned_view = looking_from(towards_after, up_after)
    return replace(camera, direction=turned_view.direction, up=turned_view.up)


def moved(camera: PhotoCamera, right_mm: float, up_mm: float) -> PhotoCamera:
    """``camera`` after the structure is moved on the page."""

    right, up = view_axes(camera)
    shift = (right_mm * right + up_mm * up) / camera.mm_per_ang
    return replace(camera, focus=_vector(np.asarray(camera.focus) - shift))


def zoomed(camera: PhotoCamera, factor: float, right_mm: float, up_mm: float) -> PhotoCamera:
    """``camera`` with the structure ``factor`` times larger about a point of the page.

    The point is given in mm to the right of and above the page's centre, and what is
    drawn there stays there.
    """

    closer = replace(camera, mm_per_ang=camera.mm_per_ang * factor)
    return moved(closer, right_mm * (1.0 - factor), up_mm * (1.0 - factor))
