"""Keeps Photo mode's figures in the project, and carries out the ``Photo album`` page.

One controller belongs to a project window. A structure viewer finds it with
:func:`album_of`, from whichever page or dialog the viewer is in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import logging
from uuid import UUID

from PySide6.QtCore import QBuffer, QIODevice, QObject, Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QMessageBox, QWidget

from mufinder.app import workflow_table_utils
from mufinder.app.page_registry import PageRegistry
from mufinder.app.photo_album_page import THUMBNAIL_PX, PhotoAlbumPage, PhotoCard
from mufinder.app.photo_mode_dialog import PhotoKeeper, PhotoModeDialog
from mufinder.app.theme import PAPER_COLOURS
from mufinder.app.viewer_dialog import release_viewer_dialog
from mufinder.domain.photos import Photo, PhotoCamera, PhotoFigure, PhotoScene
from mufinder.domain.routes import PAGE_ROUTE_PROPERTY, PHOTO_ALBUM_ROUTE
from mufinder.domain.text import plural
from mufinder.services.photos import (
    copy_of,
    copy_thumbnail,
    delete_photo_files,
    figure_of,
    new_photo,
    new_photo_name,
    photos_in_order,
    thumbnail_path,
    with_figure,
    write_thumbnail,
)
from mufinder.services.project_document import ProjectDocument


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PhotoAlbumDeps:
    """What the controller needs of the window it belongs to."""

    document: Callable[[], ProjectDocument | None]
    window: QWidget
    #: Saves one photo of the project, or its removal, and nothing else.
    save_photo: Callable[[ProjectDocument, UUID], None]
    show_status: Callable[[str], None]
    #: The title and route of the page a structure viewer belongs to.
    page_of: Callable[[QWidget], tuple[str, str]]
    show_page: Callable[[str], bool]
    build_page: Callable[[], PhotoAlbumPage]


class PhotoAlbumController(QObject):
    """Saves, lists, opens and deletes the photos of the project that is open."""

    def __init__(self, deps: PhotoAlbumDeps) -> None:
        super().__init__(deps.window)
        self._deps = deps
        self._page: PhotoAlbumPage | None = None

    def page(self) -> PhotoAlbumPage:
        """The page, built the first time it is asked for. ``refresh`` fills it."""

        if self._page is None:
            self._page = page = self._deps.build_page()
            page.open_requested.connect(self.open)
            page.rename_requested.connect(self.rename)
            page.export_requested.connect(self.export)
            page.source_requested.connect(self.show_source)
            page.duplicate_requested.connect(self.duplicate)
            page.delete_requested.connect(self.delete)
        return self._page

    def register(self, registry: PageRegistry) -> None:
        registry.register(PHOTO_ALBUM_ROUTE, self.page, lazy=True, on_show=self.refresh)

    def refresh(self) -> None:
        """List the photos of the project, if the page has been built."""

        if self._page is None:
            return
        document = self._deps.document()
        photos = [] if document is None else photos_in_order(document)
        self._page.set_photos(
            [
                PhotoCard(
                    photo.id,
                    photo.name,
                    photo.source_name,
                    f"{photo.modified_at.astimezone():%Y-%m-%d}",
                    _thumbnail(str(thumbnail_path(document, photo.id))),
                )
                for photo in photos
            ]
        )

    def new(self, scene: PhotoScene, camera: PhotoCamera, viewer: QWidget) -> None:
        """Open the structure of a ``viewer`` in Photo mode, to be saved to the album."""

        parent = viewer.window()
        document = self._deps.document()
        if document is None:
            _run(PhotoModeDialog(scene, camera, parent))
            return
        source = self._deps.page_of(viewer)
        saved: Photo | None = None

        def save(name: str, figure: PhotoFigure, thumbnail: QImage) -> bool:
            nonlocal saved
            photo = with_figure(saved, figure) if saved else new_photo(name, figure, source)
            if not self._keep(document, photo, thumbnail):
                return False
            saved = photo
            return True

        keeper = PhotoKeeper(save, new_photo_name(document, source[0]))
        _run(PhotoModeDialog(scene, camera, parent, keeper=keeper))

    def open(self, photo_id: UUID) -> None:
        """Open a photo again, as it was saved."""

        dialog = self._dialog_of(photo_id)
        if dialog is not None:
            _run(dialog)

    def export(self, photo_id: UUID) -> None:
        dialog = self._dialog_of(photo_id)
        if dialog is None:
            return
        try:
            dialog.export_figure(self._deps.window)
        finally:
            release_viewer_dialog(dialog)

    def rename(self, photo_id: UUID) -> None:
        document, photo = self._deps.document(), self._photo(photo_id)
        if document is None or photo is None:
            return
        name, accepted = workflow_table_utils.prompt_text(
            self._deps.window, "Rename photo", "Name", accept_label="Rename", text=photo.name
        )
        if accepted and name.strip() and name.strip() != photo.name:
            self._keep(document, replace(photo, name=name.strip()))

    def duplicate(self, photo_ids: Sequence[UUID]) -> None:
        document = self._deps.document()
        if document is None:
            return
        copies = []
        for photo_id in photo_ids:
            if (photo := document.photos.get(photo_id)) is not None:
                copy = copy_of(document, photo)
                if not self._put(document, copy.id, copy, "A copy could not be saved"):
                    break
                copy_thumbnail(document, photo_id, copy.id)
                copies.append(copy.id)
        else:
            self._deps.show_status(f"Copied {plural(len(copies), 'photo')}")
        self.refresh()
        if self._page is not None and copies:
            self._page.select(copies)

    def delete(self, photo_ids: Sequence[UUID]) -> None:
        """Delete photos and their files, once confirmed."""

        document = self._deps.document()
        if document is None:
            return
        going = {row: document.photos[row] for row in photo_ids if row in document.photos}
        if not going:
            return
        names = [photo.name for photo in going.values()]
        one = len(going) == 1
        if not workflow_table_utils.confirm_destructive(
            self._deps.window,
            "Delete photo" if one else "Delete photos",
            f"Delete '{names[0]}'?" if one else f"Delete {plural(len(going), 'photo')}?",
            "The structure it was made from is not affected."
            if one
            else "The structures they were made from are not affected.",
            accept_label="Delete photo" if one else "Delete photos",
            detailed_text="" if one else "\n".join(names),
        ):
            return
        for photo_id in going:
            if not self._put(document, photo_id, None, "A photo could not be deleted"):
                break
            # Its files go last: until its record is gone the photo is still in the project.
            delete_photo_files(document, [photo_id])
        else:
            self._deps.show_status(f"Deleted {plural(len(going), 'photo')}")
        self.refresh()

    def show_source(self, photo_id: UUID) -> None:
        photo = self._photo(photo_id)
        if photo is not None and photo.source_route:
            self._deps.show_page(photo.source_route)

    def _photo(self, photo_id: UUID) -> Photo | None:
        document = self._deps.document()
        return None if document is None else document.photos.get(photo_id)

    def _dialog_of(self, photo_id: UUID) -> PhotoModeDialog | None:
        document, photo = self._deps.document(), self._photo(photo_id)
        if document is None or photo is None:
            return None
        try:
            figure = figure_of(photo)
        except ValueError as exc:
            QMessageBox.warning(
                self._deps.window, "Photo not opened", f"'{photo.name}' cannot be shown: {exc}."
            )
            return None

        def save(_name: str, changed: PhotoFigure, thumbnail: QImage) -> bool:
            return self._keep(document, with_figure(photo, changed), thumbnail)

        return PhotoModeDialog(
            figure.scene,
            figure.first_camera,
            self._deps.window,
            keeper=PhotoKeeper(save, photo.name, saved=figure),
        )

    def _keep(
        self, document: ProjectDocument, photo: Photo, thumbnail: QImage | None = None
    ) -> bool:
        """Save ``photo`` and list it. Whether that could be done."""

        kept = self._put(document, photo.id, photo, "The photo could not be saved")
        if kept and thumbnail is not None:
            write_thumbnail(document, photo.id, _png(thumbnail))
        self.refresh()
        return kept

    def _put(
        self, document: ProjectDocument, photo_id: UUID, photo: Photo | None, failure: str
    ) -> bool:
        """Set or remove one photo, here and on disk, or say ``failure`` and do neither."""

        before = document.photos.get(photo_id)
        _set(document, photo_id, photo)
        try:
            self._deps.save_photo(document, photo_id)
        except (OSError, ValueError) as exc:
            _LOG.warning("%s: %s", failure, exc)
            _set(document, photo_id, before)
            self._deps.show_status(failure)
            return False
        return True


def album_of(widget: QWidget | None) -> PhotoAlbumController | None:
    """The album of the project window that ``widget`` is in or was opened from."""

    while widget is not None:
        for child in widget.children():
            if isinstance(child, PhotoAlbumController):
                return child
        widget = widget.parentWidget()
    return None


def page_route_of(widget: QWidget | None) -> str | None:
    """The page that ``widget`` or a window it is in says it belongs to, if one does."""

    while widget is not None:
        if route := widget.property(PAGE_ROUTE_PROPERTY):
            return route
        widget = widget.parentWidget()
    return None


def _set(document: ProjectDocument, photo_id: UUID, photo: Photo | None) -> None:
    if photo is None:
        document.photos.pop(photo_id, None)
    else:
        document.photos[photo_id] = photo


def _run(dialog: PhotoModeDialog) -> None:
    try:
        dialog.exec()
    finally:
        release_viewer_dialog(dialog)


def _png(image: QImage) -> bytes:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(buffer.data().data())


def _thumbnail(path: str) -> QPixmap:
    """The picture at ``path`` in the middle of a square, or a blank page without one."""

    side = 2 * THUMBNAIL_PX
    picture = QPixmap(path)
    if picture.isNull():
        picture = QPixmap(side, round(0.8 * side))
        picture.fill(QColor(PAPER_COLOURS.paper))
    return picture.scaled(
        side,
        side,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
