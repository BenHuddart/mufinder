"""Photo mode atoms, and a stand-in for ``PhotoRenderer`` that records what was asked for."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from mufinder.domain.photos import (
    AtomKey,
    PhotoAtom,
    PhotoCamera,
    PhotoDrawing,
    PhotoEdits,
    PhotoFigure,
    PhotoScene,
    PhotoSurface,
)
from mufinder.science.photo_scene import view_axes
from mufinder.science.photo_surfaces import surface_of


def photo_atom(symbol, position, color=(1.0, 0.0, 0.0), radius=0.5, *args, **kwargs) -> PhotoAtom:
    """An atom whose group is its symbol, and whose key is its position unless given."""

    kwargs.setdefault("group", symbol or "Marker")
    kwargs.setdefault("key", AtomKey(f"{kwargs['group']} {position}"))
    return PhotoAtom(symbol, position, color, radius, *args, **kwargs)


def photo_surface(name="Isosurface 1", z=2.0, opacity=0.5, side=4.0) -> PhotoSurface:
    """A red square across a cubic cell of ``side`` Å, ``z`` Å up."""

    corners = [(0.0, 0.0, z), (side, 0.0, z), (side, side, z), (0.0, side, z)]
    return surface_of(name, corners, [(0, 1, 2), (0, 2, 3)], (1.0, 0.0, 0.0), opacity)


class FakePhotoRenderer:
    def __init__(self) -> None:
        self.scenes: list[PhotoDrawing] = []
        self.scene_images: list[tuple[PhotoCamera, int, int, float]] = []
        self.shut_down = False

    def set_scene(self, scene: PhotoDrawing) -> None:
        self.scenes.append(scene)

    def scene_image(
        self, camera: PhotoCamera, width: int, height: int, px_per_mm: float, progress=None
    ) -> QImage:
        if progress is not None:
            progress(1, 1)
        self.scene_images.append((camera, width, height, px_per_mm))
        return self._clear(width, height)

    def triad_image(self, _camera: PhotoCamera, side: int) -> QImage:
        image = self._clear(side, side)
        image.fill(Qt.GlobalColor.red)
        return image

    def triad_letter_places(self, camera: PhotoCamera) -> np.ndarray:
        return 0.8 * np.eye(3) @ np.column_stack(view_axes(camera))

    def shutdown(self) -> None:
        self.shut_down = True

    @staticmethod
    def _clear(width: int, height: int) -> QImage:
        image = QImage(width, height, QImage.Format.Format_RGBA8888_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        return image


def photo_figure(atoms=(), **parts) -> PhotoFigure:
    """A figure of ``atoms`` in a 4 Å cube, seen down c on a page of one column's width."""

    camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (2.0, 2.0, 2.0), 8.0)
    cell = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
    return PhotoFigure(
        PhotoScene(tuple(atoms) or (photo_atom("Fe", (2.0, 2.0, 2.0)),), cell),
        **{
            "edits": PhotoEdits(),
            "camera": camera,
            "first_camera": camera,
            "page_mm": (86.0, 70.0),
            "axes_side_mm": 18.0,
            "axes_corner_mm": (2.0, 50.0),
            **parts,
        },
    )
