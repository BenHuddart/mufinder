"""The Photo mode window's controls."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMessageBox
from PySide6.QtTest import QTest

from mufinder.app import photo_mode_dialog, workflow_table_utils
from mufinder.app.photo_mode_dialog import PhotoKeeper, PhotoModeDialog
from mufinder.domain.photos import PhotoState
from mufinder.domain.photos import AtomStyle, PhotoScene, pair_of
from mufinder.science.photo_scene import (
    at_angles,
    fitted,
    looking_from,
    turned,
    turned_about,
    zoomed,
)
from mufinder.services.photo_sources import PhotoUpdate, SourceCheck
from tests.support.photo_fakes import FakePhotoRenderer, photo_atom, photo_surface

_FE = photo_atom("Fe", (2.0, 2.0, 2.0))
_O, _FAR_O = photo_atom("O", (3.8, 2.0, 2.0)), photo_atom("O", (2.0, 0.5, 5.0))
_SCENE = PhotoScene(
    (_FE, _O, _FAR_O),
    ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 6.0)),
    show_bonds=True,
)


@pytest.fixture
def dialog(qapp, monkeypatch):
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    dialog = PhotoModeDialog(_SCENE, looking_from((1.0, 0.5, 0.4), (0.0, 0.0, 1.0)))
    dialog.show()
    qapp.processEvents()
    yield dialog
    dialog.close()


def _keeper(save=lambda *_photo: True, check=SourceCheck(PhotoState.CURRENT), update=None):
    return PhotoKeeper(save, "Host", lambda _scene: check, update)


def _type(field, text: str) -> None:
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def test_the_toggles_start_as_the_viewer_had_them_and_change_the_figure(dialog) -> None:
    renderer = dialog._held_viewers[0]
    assert [toggle.isChecked() for toggle in (dialog._cell, dialog._bonds, dialog._axes)] == [
        True,
        True,
        True,
    ]

    dialog._bonds.click()
    dialog._cell.click()
    assert (renderer.scenes[-1].show_cell, renderer.scenes[-1].bonds) == (False, ())
    dialog._axes.click()
    assert not dialog._canvas._triad.isVisible()


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_both_delete_keys_hide_the_selection_and_undo_brings_it_back(dialog, key) -> None:
    canvas = dialog._canvas
    canvas.setFocus()
    canvas.select([_O.key], [pair_of(_FE.key, _O.key)])

    QTest.keyClick(canvas, key)

    assert dialog._editor.edits.hidden_atoms == {_O.key}
    assert canvas.selected_atoms() == frozenset()
    assert dialog._held_viewers[0].scenes[-1].atoms == (_FE, _FAR_O)

    QTest.keySequence(dialog, QKeySequence.StandardKey.Undo)
    assert len(dialog._held_viewers[0].scenes[-1].atoms) == 3
    assert not dialog._undo.isEnabled()
    QTest.keySequence(dialog, QKeySequence.StandardKey.Redo)
    assert len(dialog._held_viewers[0].scenes[-1].atoms) == 2
    assert not dialog._redo.isEnabled()


def test_a_delete_key_in_a_field_edits_the_field_alone(dialog) -> None:
    dialog._canvas.select([_FE.key])
    field = dialog._panel.atom_radius
    field.setFocus()
    QTest.keyClick(field, Qt.Key.Key_Backspace)
    assert dialog._editor.edits.hidden_atoms == frozenset()


def test_undo_takes_back_a_toggle_and_a_style_typed_in_a_field(dialog) -> None:
    dialog._bonds.click()
    dialog._panel.atoms.setCurrentIndex(dialog._panel.atoms.findData("Fe"))
    _type(dialog._panel.atom_radius, "0.8")
    assert dialog._editor.edits.groups == {"Fe": AtomStyle(radius=0.8)}

    # The field has the focus, with nothing typed since: the window's undo works from it.
    QTest.keySequence(dialog._panel.atom_radius, QKeySequence.StandardKey.Undo)
    assert dialog._editor.edits.groups == {}
    assert dialog._panel.atom_radius.text() == "0.5"
    dialog._undo.click()
    assert dialog._bonds.isChecked()
    assert dialog._held_viewers[0].scenes[-1].bonds


def test_undo_works_from_every_number_field_with_nothing_typed(dialog) -> None:
    for field in (
        dialog._width,
        dialog._height,
        dialog._axes_size,
        dialog._panel.cell_width,
        *dialog._angle_fields,
        dialog._turn_step,
    ):
        dialog._bonds.click()
        assert not dialog._bonds.isChecked()
        QTest.keySequence(field, QKeySequence.StandardKey.Undo)
        assert dialog._bonds.isChecked(), field.accessibleName()


def test_a_wider_boundary_keeps_the_figure_filling_the_page(dialog) -> None:
    canvas = dialog._canvas
    first = canvas.camera
    panel = dialog._panel
    _type(panel.ranges[2][1], "2")

    assert len(canvas._drawing.atoms) == 6
    assert canvas.camera.mm_per_ang < first.mm_per_ang
    assert canvas.camera == fitted(first, canvas._drawing, *canvas.page_mm())

    # Moved and zoomed since, it comes back just so.
    canvas.set_camera(zoomed(canvas.camera, 1.5, 3.0, 2.0))
    moved = canvas.camera
    dialog._undo.click()
    dialog._redo.click()
    assert canvas.camera.mm_per_ang == pytest.approx(moved.mm_per_ang)
    assert canvas.camera.focus == pytest.approx(moved.focus)


def test_select_all_selects_the_group_in_the_figure(dialog) -> None:
    dialog._panel.atoms.setCurrentIndex(dialog._panel.atoms.findData("O"))
    dialog._panel.select_group.click()
    assert dialog._canvas.selected_atoms() == {_O.key, _FAR_O.key}
    assert dialog._panel.selection_label.text() == "2 atoms selected"


def test_the_view_buttons_look_along_the_lattice_and_reset_from_the_default_side(dialog) -> None:
    for button, direction in zip(dialog._views, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), strict=True):
        button.click()
        assert dialog._canvas.camera.direction == pytest.approx(direction)

    dialog._reset.click()
    # 20° up and 45° round from x, as the structure viewer's Reset view.
    assert dialog._canvas.camera.direction == pytest.approx((0.66446, 0.66446, 0.34202), abs=1e-5)
    assert dialog._canvas.camera.up == pytest.approx((-0.24184, -0.24184, 0.93969), abs=1e-5)


def _angles(dialog) -> list[str]:
    return [field.text() for field in dialog._angle_fields]


def test_the_view_takes_the_angles_typed_and_shows_those_it_has(dialog) -> None:
    canvas = dialog._canvas
    dialog._views[0].click()
    assert _angles(dialog) == ["0", "-90", "-90"]
    before = canvas.camera

    # Here x and z turn about the same line: the angle typed stays all the same.
    _type(dialog._angle_fields[0], "10")
    assert _angles(dialog) == ["10", "-90", "-90"]
    assert canvas.camera == at_angles(before, (10.0, -90.0, -90.0))

    _type(dialog._angle_fields[1], "20.25")
    assert canvas.camera == at_angles(before, (10.0, 20.25, -90.0))

    # Leaving a field as it was does not round the view to what the fields show.
    for view in (turned(before, 1.2345, 6.789), at_angles(before, (-0.004, 20.0, 30.0))):
        canvas.set_camera(view)
        for field in dialog._angle_fields:
            QTest.keyClick(field, Qt.Key.Key_Return)
            field.clear()
            QTest.keyClick(field, Qt.Key.Key_Return)
        assert canvas.camera == view


def test_the_turn_buttons_turn_the_view_by_the_step(dialog) -> None:
    canvas = dialog._canvas
    camera = canvas.camera
    dialog._turns[1][0].click()
    camera = turned_about(camera, 1, 1.0)
    assert canvas.camera == camera

    _type(dialog._turn_step, "0.5")
    for axis, buttons in enumerate(dialog._turns):
        for button, step in zip(buttons, (0.5, -0.5), strict=True):
            shown = _angles(dialog)
            button.click()
            camera = turned_about(camera, axis, step)
            assert canvas.camera == camera, button.accessibleName()
            assert _angles(dialog) != shown

    # A click that leaves the focus in a field, as on macOS, still counts what is typed there.
    field = dialog._angle_fields[0]
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "40")
    dialog._turns[0][0].click()
    assert field.text() == "40.5"


def test_the_page_and_axes_take_the_sizes_typed(dialog) -> None:
    _type(dialog._width, "178")
    _type(dialog._height, "90.5")
    _type(dialog._axes_size, "25")
    assert dialog._canvas.page_mm() == (178.0, 90.5)
    assert dialog._canvas.triad_side_mm() == 25.0
    # Enter set the sizes and pressed nothing.
    assert dialog.isVisible()

    dialog._canvas.set_triad_side_mm(12.0)
    assert dialog._axes_size.text() == "12"
    # A blank field goes back to the size in use, however it was set.
    for field, size in ((dialog._axes_size, "12"), (dialog._height, "90.5")):
        field.clear()
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.text() == size


def test_the_page_zoom_buttons_show_the_zoom(dialog) -> None:
    dialog._actual_size.click()
    assert dialog._zoom_label.text() == "100%"
    dialog._zoom_in.click()
    assert dialog._zoom_label.text() == "125%"
    dialog._zoom_out.click()
    assert dialog._zoom_label.text() == "100%"


def test_export_starts_from_the_choices_made_last(dialog, monkeypatch) -> None:
    asked = []

    def export(_parent, canvas, last, _name):
        asked.append((canvas, last))
        return replace(last, dpi=1200)

    monkeypatch.setattr(photo_mode_dialog, "export_figure", export)
    dialog._export.click()
    dialog._export.click()
    assert [last.dpi for _canvas, last in asked] == [600, 1200]
    assert asked[0][0] is dialog._canvas


def test_the_page_takes_a_journal_s_width_and_fits_the_figure(dialog) -> None:
    presets = dialog._width_preset
    assert presets.currentText() == "One column (86 mm)"
    presets.setCurrentIndex(2)
    presets.activated.emit(2)
    assert dialog._canvas.page_mm() == (178.0, 70.0)
    assert dialog._width.text() == "178"
    _type(dialog._width, "100")
    assert presets.currentText() == "Other width"

    dialog._axes.click()
    dialog._trim.click()
    width, height = dialog._canvas.page_mm()
    assert (width, height) < (100.0, 70.0)
    assert (dialog._width.value(), dialog._height.value()) == (width, height)


def test_closing_releases_the_renderer(dialog) -> None:
    dialog._close.click()
    assert dialog._held_viewers[0].shut_down


def test_the_legend_toggle_and_the_panel_agree(dialog) -> None:
    dialog._legend.click()
    assert dialog._text_panel.show_legend.isChecked()
    assert [entry.name for entry in dialog._canvas._notes.legend] == ["Fe", "O"]
    dialog._text_panel.show_legend.click()
    assert not dialog._legend.isChecked()
    dialog._undo.click()
    assert dialog._legend.isChecked()


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_labels_are_put_beside_atoms_moved_and_removed(dialog, monkeypatch, key) -> None:
    canvas, panel = dialog._canvas, dialog._text_panel
    assert not panel.label_atoms.isEnabled()
    canvas.select([_FE.key, _O.key])
    panel.label_atoms.click()
    assert canvas.selected_labels() == {1, 2}
    assert canvas.selected_atoms() == frozenset()
    assert dialog._tabs.currentIndex() == 1
    labels = dialog._editor.edits.notes.labels
    assert [(label.text, label.atom) for label in labels.values()] == [
        (None, _FE.key),
        (None, _O.key),
    ]
    right, up = labels[1].place
    assert (right, up) > (0.0, 0.0)

    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_Left)
    assert dialog._editor.edits.notes.labels[1].place[0] == pytest.approx(right - 0.5)

    asked = []
    monkeypatch.setattr(
        "mufinder.app.workflow_table_utils.confirm_destructive",
        lambda *args, **_kwargs: asked.append(args) or len(asked) > 1,
    )
    QTest.keyClick(canvas, key)
    assert len(dialog._editor.edits.notes.labels) == 2
    QTest.keyClick(canvas, key)
    assert dialog._editor.edits.notes.labels == {}
    assert dialog._editor.edits.hidden_atoms == frozenset()
    dialog._undo.click()
    assert set(canvas._note_items) == {1, 2}


def test_a_double_click_opens_a_label_s_text(dialog) -> None:
    canvas, panel = dialog._canvas, dialog._text_panel
    panel.add_text.click()
    dialog._tabs.setCurrentIndex(0)
    canvas.select_labels([])
    at = canvas.mapFromScene(canvas._note_items[1].box().center())
    QTest.mouseDClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=at)
    assert dialog._tabs.currentIndex() == 1
    assert panel.label_text.line.selectedText() == "Text"
    _type(panel.label_text.line, "(a)")
    assert canvas._notes.labels[1].text == "(a)"


@pytest.mark.parametrize("close", ["reject", "close"])
@pytest.mark.parametrize(
    ("answer", "kept", "closed"),
    [("save", 1, True), ("discard", 0, True), ("keep", 0, False)],
)
def test_closing_asks_about_changes_not_saved(
    qapp, monkeypatch, close, answer, kept, closed
) -> None:
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    asked, saved = [], []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_choice",
        lambda *_args, **_kwargs: asked.append(1) or answer,
    )
    monkeypatch.setattr(workflow_table_utils, "prompt_text", lambda *_a, **_k: ("Sites", True))
    keeper = _keeper(lambda *photo: saved.append(photo) or True)
    dialog = PhotoModeDialog(_SCENE, looking_from((1, 0, 0), (0, 0, 1)), keeper=keeper)
    dialog.show()
    dialog._cell.click()
    getattr(dialog, close)()
    assert (len(asked), len(saved)) == (1, kept)
    assert dialog.isVisible() is not closed
    assert dialog._canvas._renderer.shut_down is closed
    answer = "discard"
    dialog.close()


def test_closing_asks_nothing_when_nothing_is_lost(qapp, monkeypatch) -> None:
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: pytest.fail())
    camera = looking_from((1, 0, 0), (0, 0, 1))
    for keeper in (None, _keeper()):
        dialog = PhotoModeDialog(_SCENE, camera, keeper=keeper)
        dialog.show()
        if keeper is None:
            dialog._cell.click()
        dialog.reject()
        assert not dialog.isVisible()


@pytest.mark.parametrize(
    ("check", "says", "can_update"),
    [
        (SourceCheck(PhotoState.CURRENT), "", False),
        (SourceCheck(PhotoState.CURRENT, unlinked=2), "not checked: 2 atoms or markers", False),
        (SourceCheck(PhotoState.NOT_LINKED, unlinked=2), "Not linked to the project", False),
        (SourceCheck(PhotoState.OUT_OF_DATE, True), "Out of date", True),
        (SourceCheck(PhotoState.SOURCE_DELETED), "Source deleted", False),
    ],
)
def test_the_window_says_how_the_figure_stands_to_the_project(
    qapp, monkeypatch, check, says, can_update
) -> None:
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    camera = looking_from((1, 0, 0), (0, 0, 1))
    dialog = PhotoModeDialog(_SCENE, camera, keeper=_keeper(check=check))
    dialog.show()
    assert says in dialog._source_note.text()
    assert dialog._source_note.isVisible() is bool(says)
    assert dialog._update.isVisible() is can_update
    dialog.close()


def test_an_update_can_be_undone_and_asks_only_about_edits_it_loses(qapp, monkeypatch) -> None:
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard")
    moved = replace(_SCENE, atoms=(replace(_SCENE.atoms[0], position=(1.0, 1.0, 1.0)),))
    stale = SourceCheck(PhotoState.OUT_OF_DATE, can_update=True)
    asked, answers, lost = [], [False, True], []

    def confirm(*args, **_kwargs) -> bool:
        asked.append(args[3])
        return answers.pop(0)

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", confirm)
    keeper = PhotoKeeper(
        lambda *_photo: True,
        "Host",
        check=lambda scene: SourceCheck(PhotoState.CURRENT) if scene is moved else stale,
        update=lambda _scene, edits: PhotoUpdate(moved, edits, tuple(lost)),
    )
    dialog = PhotoModeDialog(_SCENE, looking_from((1, 0, 0), (0, 0, 1)), keeper=keeper)
    dialog.show()
    dialog._update.click()
    assert asked == []
    assert dialog.figure().scene is moved
    assert dialog._source_note.text() == ""
    dialog._undo.click()
    assert dialog.figure().scene is _SCENE
    assert "Out of date" in dialog._source_note.text()

    lost[:] = [f"the label of #{number} O" for number in range(1, 6)]
    dialog._update.click()
    assert dialog.figure().scene is _SCENE
    dialog._update.click()
    assert dialog.figure().scene is moved
    assert asked[0] == (
        "This leaves out the label of #1 O, the label of #2 O, the label of #3 O and 2 more."
    )
    dialog.close()


def test_an_update_that_fails_says_why_and_changes_nothing(qapp, monkeypatch) -> None:
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: said.append(args[2]))

    def fail(*_args):
        raise ValueError("the structures do not match")

    keeper = _keeper(check=SourceCheck(PhotoState.OUT_OF_DATE, True), update=fail)
    dialog = PhotoModeDialog(_SCENE, looking_from((1, 0, 0), (0, 0, 1)), keeper=keeper)
    dialog._update.click()
    assert said == ["It stays as it is: the structures do not match."]
    assert dialog.figure().scene is _SCENE
    dialog.close()


def test_spins_and_surfaces_have_a_tab_only_when_the_figure_has_them(qapp, monkeypatch) -> None:
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    camera = looking_from((1, 0, 0), (0, 0, 1))

    def tabs(dialog) -> list[str]:
        shown = [n for n in range(dialog._tabs.count()) if dialog._tabs.isTabVisible(n)]
        return [dialog._tabs.tabText(n) for n in shown]

    plain = PhotoModeDialog(_SCENE, camera)
    assert tabs(plain) == ["Structure", "Text", "Polyhedra"]
    plain.close()

    atoms = (replace(_SCENE.atoms[0], spin=(0.0, 0.0, 1.0)), *_SCENE.atoms[1:])
    scene = replace(_SCENE, atoms=atoms, surfaces=(photo_surface(),), show_spins=False)
    dialog = PhotoModeDialog(scene, camera, keeper=_keeper())
    dialog.show()
    assert tabs(dialog) == ["Structure", "Text", "Polyhedra", "Spins", "Isosurfaces"]
    # The theme's tabs, with room for every title in full.
    bar = dialog._tabs.tabBar()
    assert dialog._tabs.objectName() == "mufinderTabs"
    assert bar.width() >= bar.sizeHint().width()
    assert dialog._source_note.text() == "Isosurfaces are not checked, and stay as they are."
    assert dialog._canvas._renderer.scenes[-1].arrows == ()
    dialog._spin_panel.show_spins.click()
    dialog._surface_panel.shown.click()
    drawn = dialog._canvas._renderer.scenes[-1]
    assert (len(drawn.arrows), drawn.surfaces) == (1, ())
    dialog._undo.click()
    assert dialog._surface_panel.shown.isChecked()
    # With nothing left to save, closing does not ask.
    dialog._undo.click()
    dialog.close()
    assert not dialog.isVisible()
