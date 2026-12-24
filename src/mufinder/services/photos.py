"""The Photo album: the figures a project keeps, and their thumbnails.

A photo is a record of the document, saved with it. The points of its isosurfaces are files
in ``photos/<id>/``, written before the record that names them. Its thumbnail is another,
which only saves drawing the figure to list it: one that is missing is no fault.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
import contextlib
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
import shutil
from uuid import UUID, uuid4

from mufinder.domain.photos import Photo, PhotoFigure
from mufinder.persistence.photo_codec import (
    figure_from_dict,
    figure_to_dict,
    surface_file,
    surface_file_name,
)
from mufinder.science.photo_surfaces import surface_arrays
from mufinder.services.polarisation_simulations import duplicate_simulation_title
from mufinder.services.project_document import ProjectDocument


def photos_in_order(document: ProjectDocument) -> list[Photo]:
    """The photos of ``document``, the last made first."""

    return sorted(
        document.photos.values(), key=lambda photo: (photo.created_at, str(photo.id)), reverse=True
    )


def new_photo_name(document: ProjectDocument, source_name: str) -> str:
    """A name no photo has yet, from the page the figure is made from."""

    stem = source_name or "Photo"
    taken = {photo.name.casefold() for photo in document.photos.values()}
    name, number = stem, 2
    while name.casefold() in taken:
        name, number = f"{stem} {number}", number + 1
    return name


def new_photo(name: str, figure: PhotoFigure, source: tuple[str, str] = ("", "")) -> Photo:
    """A photo of ``figure``, made from the page of a title and route."""

    now = datetime.now(UTC)
    return Photo(name, figure_to_dict(figure), *source, created_at=now, modified_at=now)


def with_figure(photo: Photo, figure: PhotoFigure) -> Photo:
    """``photo`` showing ``figure`` from now on."""

    return replace(photo, figure=figure_to_dict(figure), modified_at=datetime.now(UTC))


def copy_of(document: ProjectDocument, photo: Photo) -> Photo:
    """A second photo like ``photo``, with a name of its own."""

    now = datetime.now(UTC)
    name = duplicate_simulation_title([p.name for p in document.photos.values()], photo.name)
    return replace(photo, id=uuid4(), name=name, created_at=now, modified_at=now)


def figure_of(document: ProjectDocument, photo: Photo) -> PhotoFigure:
    """The figure ``photo`` shows. Raises ``ValueError`` if it cannot be read."""

    folder = _folder(document, photo.id)
    figure = figure_from_dict(photo.figure, lambda name: (folder / Path(name).name).read_bytes())
    for surface in figure.scene.surfaces:
        surface_arrays(surface)
    return figure


def write_surfaces(document: ProjectDocument, photo_id: UUID, figure: PhotoFigure) -> None:
    """Write the isosurfaces of ``figure`` that photo ``photo_id`` has no file of yet.

    Raises ``OSError`` if one cannot be written.
    """

    for surface in figure.scene.surfaces:
        _write_new(
            _folder(document, photo_id) / surface_file_name(surface),
            partial(surface_file, surface),
        )


def copy_surfaces(document: ProjectDocument, photo_id: UUID, copy_id: UUID) -> None:
    """Copy the isosurfaces of one photo for another. Raises ``OSError`` if that fails."""

    for name in _surface_files(document.photos.get(photo_id)):
        _write_new(
            _folder(document, copy_id) / name, (_folder(document, photo_id) / name).read_bytes
        )


def drop_unused_surfaces(document: ProjectDocument, photo_id: UUID) -> None:
    """Delete the isosurfaces that photo ``photo_id``, as it is saved now, does not show."""

    used = _surface_files(document.photos.get(photo_id))
    for path in _folder(document, photo_id).glob("surface-*"):
        if path.name not in used:
            with contextlib.suppress(OSError):
                path.unlink()


def _surface_files(photo: Photo | None) -> set[str]:
    """The names of the files that ``photo`` has its isosurfaces in."""

    if photo is None:
        return set()
    scene = photo.figure.get("scene")
    surfaces = scene.get("surfaces", ()) if isinstance(scene, dict) else ()
    return {
        Path(surface["file"]).name
        for surface in surfaces
        if isinstance(surface, dict) and isinstance(surface.get("file"), str)
    }


def _write_new(path: Path, contents: Callable[[], bytes]) -> None:
    """Write a file whose name is of what it holds, whole or not at all."""

    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = contents()
    unfinished = path.with_name(f"{path.name}.part")
    try:
        unfinished.write_bytes(data)
        unfinished.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            unfinished.unlink(missing_ok=True)
        raise


def thumbnail_path(document: ProjectDocument, photo_id: UUID) -> Path:
    return _folder(document, photo_id) / "thumbnail.png"


def write_thumbnail(document: ProjectDocument, photo_id: UUID, png: bytes) -> None:
    """Keep a small picture of a photo. One that cannot be written is left out."""

    with contextlib.suppress(OSError):
        path = thumbnail_path(document, photo_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)


def copy_thumbnail(document: ProjectDocument, photo_id: UUID, copy_id: UUID) -> None:
    with contextlib.suppress(OSError):
        write_thumbnail(document, copy_id, thumbnail_path(document, photo_id).read_bytes())


def delete_photo_files(document: ProjectDocument, photo_ids: Collection[UUID]) -> None:
    """Delete the folders of photos that the project on disk no longer has."""

    for photo_id in photo_ids:
        shutil.rmtree(_folder(document, photo_id), ignore_errors=True)


def _folder(document: ProjectDocument, photo_id: UUID) -> Path:
    return document.project_root / "photos" / str(photo_id)
