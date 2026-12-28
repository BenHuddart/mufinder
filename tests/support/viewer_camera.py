"""Turn a shown ``AtomicStructureViewer`` as a mouse would, and read where it looks."""

from __future__ import annotations

import numpy as np

from mufinder.app.atomic_structure_viewer import AtomicStructureViewer


def camera_direction(viewer: AtomicStructureViewer) -> tuple[float, ...]:
    """The unit vector the live camera looks along."""

    camera = viewer._canvas.plotter.camera
    along = np.asarray(camera.focal_point, dtype=float) - np.asarray(camera.position, dtype=float)
    return tuple(float(value) for value in along / np.linalg.norm(along))


def turn_and_zoom(viewer: AtomicStructureViewer) -> tuple[float, ...]:
    """Turn the live camera off its default side and zoom in; return where it then looks.

    The viewer is not told, as when a refresh comes before its next camera poll.
    """

    camera = viewer._canvas.plotter.camera
    focal = np.asarray(camera.focal_point, dtype=float)
    distance = float(np.linalg.norm(np.asarray(camera.position, dtype=float) - focal))
    towards = np.array([0.6, -0.64, 0.48])
    camera.position = tuple(focal + distance * towards)
    camera.up = (0.0, 0.0, 1.0)
    camera.parallel_scale = 0.4 * camera.parallel_scale
    return camera_direction(viewer)
