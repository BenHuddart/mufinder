"""The lighting controls of Photo mode's ``Structure`` tab."""

from __future__ import annotations

from dataclasses import replace
import math

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from mufinder.app.theme import PAPER_COLOURS, SPACING, current_palette, style_slider
from mufinder.domain.photos import LIGHTING_STYLES, PhotoLighting
from mufinder.services.photo_editing import PhotoEditor

_STYLES = (
    ("Matt", "matt"),
    ("Glossy", "glossy"),
    ("Soft", "soft"),
    ("Studio", "studio"),
    ("Dramatic", "dramatic"),
)
_SLIDERS = (
    ("shadows", "Shadows", "How dark the side away from the light is."),
    ("highlights", "Highlights", "How bright the shine on each atom and bond is."),
    ("contact", "Contact shading", "How much atoms darken the atoms and bonds close to them."),
)
_BALL_PX = 88
#: How far from the ball's middle the lamp may go, in radii. At 1 it is level with the page.
_FARTHEST = 0.98
#: How far an arrow key moves the lamp.
_KEY_STEP = 0.05
_KEYS = {
    Qt.Key.Key_Left: (-_KEY_STEP, 0.0),
    Qt.Key.Key_Right: (_KEY_STEP, 0.0),
    Qt.Key.Key_Up: (0.0, _KEY_STEP),
    Qt.Key.Key_Down: (0.0, -_KEY_STEP),
}


class LightBall(QWidget):
    """A ball with a dot where the light falls on it, which can be dragged.

    ``grabbed`` comes before a drag or a new press of an arrow key, and ``moved`` gives each
    place the dot is moved to.
    """

    grabbed = Signal()
    moved = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._light = (0.0, 0.0)
        self.setFixedSize(_BALL_PX, _BALL_PX)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Light direction")
        self.setToolTip("Drag the dot to where the light comes from, or use the arrow keys.")

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return QSize(_BALL_PX, _BALL_PX)

    def light(self) -> tuple[float, float]:
        return self._light

    def set_light(self, light: tuple[float, float]) -> None:
        self._light = light
        self.update()

    def point_of(self, light: tuple[float, float]) -> QPointF:
        """Where on the widget the dot is for ``light``."""

        ball = self._ball()
        return ball.center() + 0.5 * ball.width() * QPointF(light[0], -light[1])

    def _ball(self) -> QRectF:
        return QRectF(self.rect()).adjusted(4.0, 4.0, -4.0, -4.0)

    def _move(self, x: float, y: float) -> None:
        shrink = min(1.0, _FARTHEST / max(math.hypot(x, y), 1e-9))
        self.set_light((round(x * shrink, 3), round(y * shrink, 3)))
        self.moved.emit(self._light)

    def _move_to(self, point: QPointF) -> None:
        ball = self._ball()
        away = (point - ball.center()) * (2.0 / ball.width())
        self._move(away.x(), -away.y())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API naming.
        if event.button() == Qt.MouseButton.LeftButton:
            self.grabbed.emit()
            self._move_to(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API naming.
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._move_to(event.position())

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API naming.
        step = _KEYS.get(Qt.Key(event.key()))
        if step is None:
            super().keyPressEvent(event)
            return
        if not event.isAutoRepeat():
            self.grabbed.emit()
        self._move(self._light[0] + step[0], self._light[1] + step[1])

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt API naming.
        palette = current_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ball, dot = self._ball(), self.point_of(self._light)
        shades = QRadialGradient(dot, ball.width())
        shades.setColorAt(0.0, QColor(PAPER_COLOURS.paper))
        shades.setColorAt(1.0, QColor(PAPER_COLOURS.cell))
        painter.setBrush(shades)
        painter.setPen(
            QPen(QColor(palette.accent), 3.0)
            if self.hasFocus()
            else QPen(QColor(palette.border), 1.0)
        )
        painter.drawEllipse(ball)
        painter.setBrush(QColor(palette.seal_gold))
        painter.setPen(QPen(QColor(PAPER_COLOURS.ink), 1.0))
        painter.drawEllipse(dot, 5.0, 5.0)
        painter.end()


class FollowedSlider(QSlider):
    """A horizontal slider that tells a change it goes on with from one that begins.

    ``going_on`` is for ``valueChanged``: it is true in a drag of the handle and at the
    repeats of an arrow key held down.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._key_repeats = False
        style_slider(self)

    def going_on(self) -> bool:
        return self.isSliderDown() or self._key_repeats

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API naming.
        self._key_repeats = event.isAutoRepeat()
        super().keyPressEvent(event)
        self._key_repeats = False


class PhotoLightingControls(QWidget):
    """Edits the lighting of ``editor``'s figure, and says so with ``edited``."""

    edited = Signal()

    def __init__(self, editor: PhotoEditor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editor = editor
        self.style_choice = QComboBox()
        self.style_choice.setAccessibleName("Lighting style")
        self.style_choice.setToolTip("Light the whole figure in this style.")
        for text, style in _STYLES:
            self.style_choice.addItem(text, style)
        self.style_choice.activated.connect(self._reset)
        self.ball = LightBall()
        self.ball.grabbed.connect(editor.stop_following)
        self.ball.moved.connect(lambda light: self._follow("light", light))

        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(SPACING.sm)
        form.setVerticalSpacing(SPACING.xs)
        form.addRow("Style", self.style_choice)
        form.addRow("Light from", self.ball)
        self.sliders: dict[str, FollowedSlider] = {}
        self._percents: dict[str, QLabel] = {}
        for part, text, tooltip in _SLIDERS:
            slider = FollowedSlider()
            slider.setAccessibleName(text)
            slider.setToolTip(tooltip)
            slider.setRange(0, 100)
            slider.sliderPressed.connect(editor.stop_following)
            slider.valueChanged.connect(lambda percent, part=part: self._slide(part, percent))
            self.sliders[part], self._percents[part] = slider, QLabel()
            row = QHBoxLayout()
            row.setSpacing(SPACING.xs)
            row.addWidget(slider, stretch=1)
            row.addWidget(self._percents[part])
            form.addRow(text, row)
        self.default = QPushButton("Default style")
        self.default.setToolTip("Take back the changes to this style.")
        self.default.setAccessibleName("Default lighting style")
        self.default.setAutoDefault(False)
        self.default.clicked.connect(self._reset)
        buttons = QHBoxLayout()
        buttons.addWidget(self.default)
        buttons.addStretch(1)
        form.addRow(buttons)
        self.refresh()

    def refresh(self) -> None:
        """Show the lighting as the edits now have it."""

        lighting = self._editor.edits.lighting
        self.style_choice.setCurrentIndex(self.style_choice.findData(lighting.style))
        self.ball.set_light(lighting.light)
        for part, slider in self.sliders.items():
            percent = round(100.0 * getattr(lighting, part))
            with QSignalBlocker(slider):
                slider.setValue(percent)
            self._percents[part].setText(f"{percent}%")
        self.default.setEnabled(lighting != self._as_at_first())

    def _as_at_first(self) -> PhotoLighting:
        return LIGHTING_STYLES[self.style_choice.currentData()]

    def _reset(self, *_args: object) -> None:
        self._editor.change(lighting=self._as_at_first())
        self.edited.emit()

    def _slide(self, part: str, percent: int) -> None:
        """Follow a slider, with one drag or one hold of a key one step to undo."""

        if not self.sliders[part].going_on():
            self._editor.stop_following()
        self._follow(part, percent / 100.0)

    def _follow(self, part: str, value: object) -> None:
        lighting = replace(self._editor.edits.lighting, **{part: value})
        self._editor.follow(f"lighting {part}", lighting=lighting)
        self.edited.emit()
