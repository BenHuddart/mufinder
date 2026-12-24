"""Saving Photo mode's figures to a project's album, and what the page does with them."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QMessageBox, QWidget
import pytest

from mufinder.app import photo_album_controller, photo_mode_dialog, workflow_table_utils
from mufinder.app.photo_album_controller import (
    PhotoAlbumController,
    PhotoAlbumDeps,
    album_of,
    page_route_of,
)
from mufinder.app.photo_album_page import PhotoAlbumPage
from mufinder.app.photo_mode_dialog import PhotoModeDialog
from mufinder.domain.models import Structure
from mufinder.domain.photos import PhotoSource
from mufinder.domain.routes import PAGE_ROUTE_PROPERTY
from mufinder.services.photos import figure_of, thumbnail_path
from mufinder.services.project_service import ProjectService
from tests.support.photo_fakes import FakePhotoRenderer, photo_figure, photo_surface

_FIGURE = photo_figure()


class _Window:
    """A project window with an album, whose saves can be made to fail."""

    def __init__(self, root) -> None:
        self.widget = QWidget()
        self.service = ProjectService()
        self.document = self.service.create_project(root / "study.mufinder", "Study")
        self.saves_fail = False
        self.status: list[str] = []
        self.shown: list[str] = []
        self.album = PhotoAlbumController(
            PhotoAlbumDeps(
                document=lambda: self.document,
                window=self.widget,
                save_photo=self._save,
                show_status=self.status.append,
                page_of=lambda _viewer: ("Host Structure", "host_structure"),
                show_page=lambda route: self.shown.append(route) or True,
                build_page=lambda: PhotoAlbumPage(self.widget),
            )
        )

    def _save(self, *photo) -> None:
        if self.saves_fail:
            raise OSError("the disk is full")
        self.service.save_photo(*photo)

    def on_disk(self):
        return self.service.load_project(self.document.project_root).photos

    def listed(self) -> list[str]:
        items = self.album.page().list
        self.album.refresh()
        return [items.item(row).text().split("\n")[0] for row in range(items.count())]


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    window = _Window(tmp_path)
    yield window
    window.widget.close()


@pytest.fixture
def in_photo_mode(monkeypatch):
    """What to do in Photo mode when it opens, given the dialog."""

    acts: list = []

    def run(dialog: PhotoModeDialog) -> int:
        acts.pop(0)(dialog)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(PhotoModeDialog, "exec", run)
    return acts


@pytest.fixture
def name(monkeypatch):
    """The names given when asked; ``None`` cancels. What was suggested is recorded."""

    given: list = []
    suggested: list[str] = []

    def prompt(_parent, _title, _label, *, accept_label, text=""):
        suggested.append(text)
        answer = given.pop(0) if given else text
        return (answer or "", answer is not None)

    monkeypatch.setattr(workflow_table_utils, "prompt_text", prompt)
    given_and_suggested = type("Names", (), {"given": given, "suggested": suggested})
    return given_and_suggested


def _new(window, acts, act=PhotoModeDialog.save_to_album) -> None:
    acts.append(act)
    window.album.new(_FIGURE.scene, _FIGURE.camera, window.widget)


def test_a_new_figure_is_saved_once_and_then_changed(window, in_photo_mode, name) -> None:
    def twice(dialog) -> None:
        assert dialog.save_to_album()
        dialog._bonds.click()
        assert dialog.save_to_album()
        assert dialog.windowTitle() == "Photo mode – Sites"

    name.given.append(" Sites ")
    _new(window, in_photo_mode, twice)
    ((photo_id, photo),) = window.on_disk().items()
    assert (photo.name, photo.source_name, photo.source_route) == (
        "Sites",
        "Host Structure",
        "host_structure",
    )
    assert name.suggested == ["Host Structure"]
    assert figure_of(window.document, photo).edits.show_bonds
    assert thumbnail_path(window.document, photo_id).stat().st_size > 0
    assert window.listed() == ["Sites"]


def test_a_photo_opens_as_it_was_saved(window, in_photo_mode, name) -> None:
    kept = []

    def arrange(dialog) -> None:
        dialog._legend.click()
        dialog._canvas.set_page_mm(120.0, 90.0)
        dialog._canvas.set_triad_side_mm(25.0)
        dialog._canvas._triad.setPos(40.0, 10.0)
        dialog._canvas.set_camera(replace(dialog._canvas.camera, mm_per_ang=6.5))
        dialog._axes.click()
        dialog.save_to_album()
        kept.append(dialog.figure())

    _new(window, in_photo_mode, arrange)
    (photo_id,) = window.document.photos

    def check(dialog) -> None:
        assert dialog.figure() == kept[0]
        assert dialog._may_close()
        assert not dialog._axes.isChecked()
        assert dialog._legend.isChecked()
        assert (dialog._width.text(), dialog._axes_size.text()) == ("120", "25")
        assert not dialog._undo.isEnabled()
        dialog._cell.click()
        dialog.save_to_album()

    in_photo_mode.append(check)
    window.album.open(photo_id)
    assert not figure_of(window.document, window.on_disk()[photo_id]).edits.show_cell
    # The name is asked for once.
    assert len(name.suggested) == 1


def test_a_figure_that_cannot_be_saved_stays_unsaved(
    window, in_photo_mode, name, monkeypatch
) -> None:
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(args[1]))
    window.saves_fail = True

    def fail(dialog) -> None:
        dialog._cell.click()
        assert not dialog.save_to_album()
        window.saves_fail = False
        assert dialog.save_to_album()
        window.saves_fail = True
        dialog._cell.click()
        assert not dialog.save_to_album()

    _new(window, in_photo_mode, fail)
    assert warned == ["Photo not saved"] * 2
    (photo,) = window.document.photos.values()
    assert not figure_of(window.document, photo).edits.show_cell
    assert window.on_disk() == {photo.id: photo}
    assert window.status == ["The photo could not be saved"] * 2


def test_photos_are_renamed_duplicated_and_shown_at_their_source(
    window, in_photo_mode, name
) -> None:
    _new(window, in_photo_mode)
    (photo_id,) = window.document.photos
    name.given.append("Muon sites")
    window.album.rename(photo_id)
    assert window.listed() == ["Muon sites"]
    window.album.duplicate([photo_id])
    assert window.listed() == ["Muon sites copy", "Muon sites"]
    assert len(window.on_disk()) == 2
    (copy_id,) = window.album.page().selected_ids()
    assert copy_id != photo_id
    assert thumbnail_path(window.document, copy_id).exists()
    window.album.show_source(copy_id)
    assert window.shown == ["host_structure"]
    window.saves_fail = True
    window.album.duplicate([photo_id])
    assert len(window.document.photos) == 2


def test_photos_are_deleted_with_their_files_once_confirmed(
    window, in_photo_mode, name, monkeypatch
) -> None:
    _new(window, in_photo_mode)
    _new(window, in_photo_mode)
    first, second = window.document.photos
    answers, asked = [False, True, True], []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *args, **_kwargs: asked.append(args[2]) or answers.pop(0),
    )
    window.album.delete([first])
    assert len(window.on_disk()) == 2
    window.saves_fail = True
    window.album.delete([first])
    assert len(window.document.photos) == 2
    assert thumbnail_path(window.document, first).exists()
    window.saves_fail = False
    window.album.delete([first, second])
    assert window.on_disk() == {}
    assert not thumbnail_path(window.document, first).parent.exists()
    assert asked == ["Delete 'Host Structure'?"] * 2 + ["Delete 2 photos?"]
    assert window.listed() == []


def test_a_damaged_photo_says_so_and_opens_nothing(
    window, in_photo_mode, name, monkeypatch
) -> None:
    _new(window, in_photo_mode)
    ((photo_id, photo),) = window.document.photos.items()
    window.document.photos[photo_id] = replace(photo, figure={})
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: said.append(args[2]))
    window.album.open(photo_id)
    window.album.export(photo_id)
    assert said == ["'Host Structure' cannot be shown: the figure is damaged."] * 2


def test_a_photo_is_exported_without_opening_it(window, in_photo_mode, name, monkeypatch) -> None:
    _new(window, in_photo_mode)
    (photo_id,) = window.document.photos
    exported = []
    monkeypatch.setattr(
        photo_mode_dialog,
        "export_figure",
        lambda parent, canvas, last, name: exported.append((parent, canvas.page_mm(), name)),
    )
    window.album.export(photo_id)
    assert exported == [(window.widget, _FIGURE.page_mm, "Host Structure")]


def test_without_a_project_there_is_nothing_to_save_to(window, in_photo_mode) -> None:
    window.document = None
    _new(window, in_photo_mode, lambda dialog: dialog._save.isEnabled() and pytest.fail())
    window.album.refresh()


def test_a_viewer_finds_the_album_through_the_dialogs_it_is_in(window, qapp) -> None:
    dialog = QDialog(window.widget)
    inner = QWidget(QDialog(dialog))
    assert album_of(inner) is window.album
    assert album_of(QWidget()) is None
    assert photo_album_controller.album_of(None) is None


def test_a_window_left_open_beside_other_pages_names_its_own(qapp) -> None:
    window = QWidget()
    analysis = QDialog(window)
    analysis.setProperty(PAGE_ROUTE_PROPERTY, "uep")
    assert page_route_of(QWidget(QDialog(analysis))) == "uep"
    assert page_route_of(QWidget(window)) is None


def test_what_is_still_being_typed_is_saved(window, in_photo_mode, name) -> None:
    def label(dialog) -> None:
        dialog.show()
        dialog._text_panel.add_text.click()
        line = dialog._text_panel.label_text.line
        line.setFocus()
        line.selectAll()
        # Neither a shortcut nor, on macOS, a click on Save takes the focus from the field.
        QTest.keyClicks(line, "(a)")
        dialog._save.click()
        assert dialog._may_close()

    _new(window, in_photo_mode, label)
    (photo,) = window.on_disk().values()
    assert [
        kept.text for kept in figure_of(window.document, photo).edits.notes.labels.values()
    ] == ["(a)"]


def test_a_photo_whose_structure_changed_says_so_and_is_updated(
    window, in_photo_mode, name
) -> None:
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.5, 0.5, 0.5]],
    )
    window.service.add_structure(window.document, host)
    atom = _FIGURE.scene.atoms[0]
    scene = replace(
        _FIGURE.scene, sources=(PhotoSource("structure", str(host.id), (atom.key.name,)),)
    )
    in_photo_mode.append(PhotoModeDialog.save_to_album)
    window.album.new(scene, _FIGURE.camera, window.widget)

    def warning() -> str:
        page = window.album.page()
        window.album.refresh()
        return page.list.item(0).text().split("\n")[-1]

    assert warning()[:2] == "20"
    host.fractional_positions[0] = [0.55, 0.5, 0.5]
    assert warning() == "Out of date"

    def update(dialog) -> None:
        dialog._update.click()
        assert dialog.figure().scene.atoms[0].position == pytest.approx((2.2, 2.0, 2.0))
        assert dialog.save_to_album()

    in_photo_mode.append(update)
    (photo_id,) = window.document.photos
    window.album.open(photo_id)
    assert warning()[:2] == "20"
    del window.document.structures[host.id]
    assert warning() == "Source deleted"


def test_a_figure_s_surfaces_are_kept_copied_and_survive_a_failed_save(
    window, in_photo_mode, name, monkeypatch
) -> None:
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(args[1:]))
    scene = replace(_FIGURE.scene, surfaces=(photo_surface(),))
    in_photo_mode.append(PhotoModeDialog.save_to_album)
    window.album.new(scene, _FIGURE.camera, window.widget)
    (photo_id,) = window.document.photos
    window.album.duplicate([photo_id])
    (copy_id,) = set(window.document.photos) - {photo_id}
    for kept in (photo_id, copy_id):
        assert figure_of(window.document, window.on_disk()[kept]).scene.surfaces == scene.surfaces

    def fail(dialog) -> None:
        dialog._cell.click()
        window.saves_fail = True
        assert not dialog.save_to_album()

    in_photo_mode.append(fail)
    window.album.open(photo_id)
    assert figure_of(window.document, window.on_disk()[photo_id]).scene.surfaces == scene.surfaces

    window.saves_fail = False
    folder = thumbnail_path(window.document, photo_id).parent
    for path in folder.glob("surface-*"):
        path.unlink()
    window.album.duplicate([photo_id])
    assert set(window.document.photos) == set(window.on_disk()) == {photo_id, copy_id}
    assert window.status[-1] == "A copy could not be saved"
    window.album.open(photo_id)
    assert warned[-1] == (
        "Photo not opened",
        "'Host Structure' cannot be shown: the file of one of its isosurfaces is missing.",
    )
