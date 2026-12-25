"""Keeping photos in a project: saving, loading, copying and deleting them."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import json
from pathlib import Path

import pytest

from mufinder.domain.photos import PhotoEdits
from mufinder.persistence.json_store import ProjectStore
from mufinder.services import photos
from mufinder.services.photos import (
    copy_of,
    copy_surfaces,
    copy_thumbnail,
    delete_photo_files,
    drop_unused_surfaces,
    figure_of,
    new_photo,
    new_photo_name,
    photos_in_order,
    thumbnail_path,
    with_figure,
    write_surfaces,
    write_thumbnail,
)
from mufinder.services.project_service import ProjectService
from tests.support.photo_fakes import photo_figure, photo_surface

pytestmark = pytest.mark.unit


@pytest.fixture
def document(tmp_path):
    return ProjectService().create_project(tmp_path / "study.mufinder", "Study")


def test_a_photo_is_saved_and_opened_with_the_project(document) -> None:
    service = ProjectService()
    photo = new_photo("Sites", photo_figure(), ("Host Structure", "host_structure"))
    document.photos[photo.id] = photo
    service.save_project(document)
    loaded = service.load_project(document.project_root)
    assert loaded.photos == {photo.id: photo}
    assert figure_of(document, loaded.photos[photo.id]) == photo_figure()

    changed = with_figure(photo, photo_figure(edits=PhotoEdits(show_bonds=True)))
    assert (changed.id, changed.created_at) == (photo.id, photo.created_at)
    assert changed.modified_at > photo.modified_at
    loaded.photos[photo.id] = changed
    service.save_project(loaded)
    path = document.project_root / "entities" / "photos" / f"{photo.id}.json"
    assert figure_of(
        document, service.load_project(document.project_root).photos[photo.id]
    ).edits.show_bonds

    del loaded.photos[photo.id]
    service.save_project(loaded)
    assert not path.exists()


def test_a_damaged_photo_does_not_keep_the_project_from_opening(document) -> None:
    service = ProjectService()
    photo = new_photo("Sites", photo_figure())
    document.photos[photo.id] = photo
    service.save_project(document)
    path = document.project_root / "entities" / "photos" / f"{photo.id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["figure"] = {"scene": 3}
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = service.load_project(document.project_root).photos[photo.id]
    assert loaded.name == "Sites"
    with pytest.raises(ValueError, match="damaged"):
        figure_of(document, loaded)


def test_names_are_of_the_source_and_each_different(document) -> None:
    assert new_photo_name(document, "") == "Photo"
    for day, expected in enumerate(("UEP", "UEP 2", "UEP 3"), start=1):
        name = new_photo_name(document, "UEP")
        assert name == expected
        # Windows can give photos made one after the other the same time.
        made = datetime(2026, 1, day, tzinfo=UTC)
        photo = replace(new_photo(name, photo_figure()), created_at=made)
        document.photos[photo.id] = photo
    assert [photo.name for photo in photos_in_order(document)] == ["UEP 3", "UEP 2", "UEP"]
    copy = copy_of(document, photo)
    assert (copy.name, copy.figure) == ("UEP 3 copy", photo.figure)
    assert copy.id != photo.id


def test_thumbnails_are_copied_and_go_with_their_photo(document) -> None:
    first, second = (new_photo("a", photo_figure()) for _ in range(2))
    copy_thumbnail(document, first.id, second.id)
    assert not thumbnail_path(document, second.id).exists()
    write_thumbnail(document, first.id, b"png")
    copy_thumbnail(document, first.id, second.id)
    delete_photo_files(document, [first.id])
    assert not thumbnail_path(document, first.id).parent.exists()
    assert thumbnail_path(document, second.id).read_bytes() == b"png"


def test_saving_a_photo_writes_nothing_else(document) -> None:
    service = ProjectService()
    photo = new_photo("Sites", photo_figure())
    document.ui_state["unrelated"] = True
    service.save_photo(document, photo.id, photo)
    loaded = service.load_project(document.project_root)
    assert loaded.photos == document.photos == {photo.id: photo}
    assert "unrelated" not in loaded.ui_state

    service.save_photo(document, photo.id, None)
    assert service.load_project(document.project_root).photos == document.photos == {}


@pytest.mark.parametrize("fails", ["state.json", "photo"])
def test_a_failed_save_keeps_the_earlier_photo_even_while_a_project_is_upgraded(
    document, monkeypatch, fails
) -> None:
    service = ProjectService()
    photo = new_photo("Sites", photo_figure())
    service.save_photo(document, photo.id, photo)
    document.ui_state["unrelated"] = True
    document.pending_migration_save = True

    write = ProjectStore.write_json

    def fail(store, path, payload) -> None:
        if path.name == fails or payload.get("name") == "Discarded":
            raise OSError("the disk is full")
        write(store, path, payload)

    with monkeypatch.context() as broken:
        broken.setattr(ProjectStore, "write_json", fail)
        with pytest.raises(OSError, match="disk is full"):
            service.save_photo(document, photo.id, replace(photo, name="Discarded"))
    assert document.photos == {photo.id: photo}
    assert ProjectService().load_project(document.project_root).photos == {photo.id: photo}

    service.save_photo(document, photo.id, replace(photo, name="Kept"))
    loaded = ProjectService().load_project(document.project_root)
    assert loaded.photos[photo.id].name == "Kept"
    assert loaded.ui_state["unrelated"]


def test_surfaces_are_files_that_go_with_their_photo(document, monkeypatch) -> None:
    figure = photo_figure()
    figure = replace(figure, scene=replace(figure.scene, surfaces=(photo_surface(),)))
    photo = new_photo("Potential", figure)
    write_surfaces(document, photo.id, figure)
    document.photos[photo.id] = photo
    assert figure_of(document, photo) == figure

    other = copy_of(document, photo)
    copy_surfaces(document, photo.id, other.id)
    assert figure_of(document, other) == figure

    # An unchanged surface is not compressed again.
    with monkeypatch.context() as unused:
        unused.setattr(photos, "surface_file", lambda _surface: pytest.fail("compressed again"))
        write_surfaces(document, photo.id, figure)

    changed = replace(figure, scene=replace(figure.scene, surfaces=(photo_surface(z=1.0),)))
    write_surfaces(document, photo.id, changed)
    drop_unused_surfaces(document, photo.id)
    assert figure_of(document, photo) == figure
    write_surfaces(document, photo.id, changed)
    document.photos[photo.id] = with_figure(photo, changed)
    drop_unused_surfaces(document, photo.id)
    assert figure_of(document, document.photos[photo.id]) == changed
    folder = thumbnail_path(document, photo.id).parent
    assert len(list(folder.iterdir())) == 1

    def fail(*_args) -> None:
        raise OSError("the disk is full")

    with monkeypatch.context() as broken:
        broken.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk is full"):
            write_surfaces(document, photo.id, figure)
    assert len(list(folder.iterdir())) == 1
