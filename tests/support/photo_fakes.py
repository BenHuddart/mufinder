"""A stand-in for ``PhotoRenderer`` that draws flat images and records what was asked for."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from mufinder.domain.photos import PhotoCamera, PhotoScene
from mufinder.science.photo_scene import view_axes


class FakePhotoRenderer:
    def __init__(self) -> None:
        self.scenes: list[PhotoScene] = []
        self.scene_images: list[tuple[PhotoCamera, int, int, float]] = []
        self.shut_down = False

    def set_scene(self, scene: PhotoScene) -> None:
        self.scenes.append(scene)

    def scene_image(self, camera: PhotoCamera, width: int, height: int, px_per_mm: float) -> QImage:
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
