"""The spin arrows of a Photo mode figure."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mufinder.domain.photos import PhotoArrow, PhotoAtom, PhotoEdits, PhotoScene, Vector

#: How long the longest arrow is until a length is set, in radii of the atom it is on: it
#: shows its head and its tail either side of the atom.
_LONGEST = 3.4
_NO_SPIN = 1e-10
#: The head's radius and length, in radii of the shaft. A short arrow has a shorter head.
_HEAD_RADIUS, _HEAD_LENGTH, _MOST_HEAD = 2.2, 5.0, 0.45


def spin_groups(scene: PhotoScene) -> list[str]:
    """The groups with atoms that have a spin, in the scene's order."""

    return list(dict.fromkeys(atom.group for atom in scene.atoms if _size(atom) > _NO_SPIN))


def default_spin_length(scene: PhotoScene) -> float:
    """How long an arrow is for each μB when no length is set, in Å."""

    most = max(scene.atoms, key=_size, default=None)
    if most is None or _size(most) <= _NO_SPIN:
        return 1.0
    return _LONGEST * most.radius / _size(most)


def spin_arrows(
    scene: PhotoScene, edits: PhotoEdits, atoms: Sequence[PhotoAtom]
) -> tuple[PhotoArrow, ...]:
    """The arrows of the ``atoms`` drawn, each through the middle of its atom."""

    style = edits.spins
    if not edits.show_spins:
        return ()
    with_spin = [a for a in atoms if _size(a) > _NO_SPIN and a.group not in style.left_out]
    if not with_spin:
        return ()
    length = default_spin_length(scene) if style.length is None else style.length
    axis = _main_axis(scene)
    arrows = []
    for atom in with_spin:
        spin, middle = np.asarray(atom.spin), np.asarray(atom.position)
        along = spin / np.linalg.norm(spin)
        half = 0.5 * length * float(np.linalg.norm(spin))
        head = min(_HEAD_LENGTH * style.radius, _MOST_HEAD * 2.0 * half)
        against = style.split and float(along @ axis) < -1e-6
        arrows.append(
            PhotoArrow(
                start=_vector(middle - half * along),
                neck=_vector(middle + (half - head) * along),
                end=_vector(middle + half * along),
                radius=style.radius,
                head_radius=_HEAD_RADIUS * style.radius,
                against=against,
                color=style.against_color if against else style.color,
                opacity=atom.opacity,
            )
        )
    return tuple(arrows)


def _main_axis(scene: PhotoScene) -> np.ndarray:
    """The axis the scene's spins lie closest to, pointing up, else along y or x."""

    spins = np.array([atom.spin for atom in scene.atoms if atom.spin is not None])
    _values, axes = np.linalg.eigh(spins.T @ spins)
    axis = axes[:, -1]
    leading = next(value for value in axis[::-1] if abs(value) > 1e-6)
    return axis if leading > 0.0 else -axis


def _size(atom: PhotoAtom) -> float:
    return 0.0 if atom.spin is None else float(np.linalg.norm(atom.spin))


def _vector(values: np.ndarray) -> Vector:
    x, y, z = (float(value) for value in values)
    return (x, y, z)
