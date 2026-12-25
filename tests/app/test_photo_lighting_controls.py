"""The lighting controls of Photo mode on their own."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest

from mufinder.app.photo_lighting_controls import PhotoLightingControls
from mufinder.domain.photos import LIGHTING_STYLES, PhotoScene
from mufinder.services.photo_editing import PhotoEditor

_CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


@pytest.fixture
def controls(qapp):
    controls = PhotoLightingControls(PhotoEditor(PhotoScene((), _CELL)))
    controls.edited.connect(controls.refresh)
    controls.show()
    yield controls
    controls.close()


def _choose(controls, style: str) -> None:
    combo = controls.style_choice
    combo.setCurrentIndex(combo.findData(style))
    combo.activated.emit(combo.currentIndex())


def test_a_style_sets_every_control_and_default_style_returns_to_it(controls) -> None:
    editor = controls._editor
    assert editor.edits.lighting == LIGHTING_STYLES["soft"]
    for style, lighting in LIGHTING_STYLES.items():
        _choose(controls, style)
        # Showing a value rounded to a percent does not change it.
        assert editor.edits.lighting == lighting
        assert controls.sliders["shadows"].value() == round(100 * lighting.shadows)
        assert controls.ball.light() == lighting.light
        assert not controls.default.isEnabled()

    controls.sliders["contact"].setValue(25)
    assert editor.edits.lighting == replace(LIGHTING_STYLES["dramatic"], contact=0.25)
    controls.default.click()
    assert editor.edits.lighting == LIGHTING_STYLES["dramatic"]


def test_the_light_is_dragged_within_the_ball_in_one_step_to_undo(controls) -> None:
    ball, editor = controls.ball, controls._editor
    QTest.mousePress(ball, Qt.MouseButton.LeftButton, pos=ball.point_of((0.5, 0.0)).toPoint())
    assert editor.edits.lighting.light == pytest.approx((0.5, 0.0), abs=0.03)
    QTest.mouseMove(ball, ball.rect().center() + QPoint(0, -500))
    QTest.mouseRelease(ball, Qt.MouseButton.LeftButton)
    x, y = editor.edits.lighting.light
    assert (x, y) == pytest.approx((0.0, 0.98), abs=0.02)
    editor.undo()
    assert editor.edits.lighting == LIGHTING_STYLES["soft"]
    assert not editor.can_undo()


def test_arrow_keys_move_the_light(controls) -> None:
    _choose(controls, "matt")
    x, y = controls.ball.light()
    for key, step in (
        (Qt.Key.Key_Left, (-0.05, 0.0)),
        (Qt.Key.Key_Up, (0.0, 0.05)),
        (Qt.Key.Key_Right, (0.05, 0.0)),
        (Qt.Key.Key_Down, (0.0, -0.05)),
    ):
        QTest.keyClick(controls.ball, key)
        x, y = x + step[0], y + step[1]
        assert controls._editor.edits.lighting.light == pytest.approx((x, y), abs=2e-3)


def test_an_arrow_key_held_on_a_slider_is_one_step_to_undo(controls, qapp) -> None:
    editor, slider = controls._editor, controls.sliders["shadows"]
    start = slider.value()
    for _hold in range(2):
        for repeat in (False, True, True):
            press = QKeyEvent(
                QKeyEvent.Type.KeyPress,
                Qt.Key.Key_Right,
                Qt.KeyboardModifier.NoModifier,
                autorep=repeat,
            )
            qapp.sendEvent(slider, press)
    for value in (start + 6, start + 3, start):
        assert editor.can_undo() == (value != start)
        assert round(100 * editor.edits.lighting.shadows) == value
        editor.undo()
