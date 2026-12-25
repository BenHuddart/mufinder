"""Paints a Photo mode figure's text: lines of it, the legend, and arrows to atoms.

Everything is measured in mm and drawn as vectors, with text kept as text, so that it
stays sharp at any size and editable in a vector export.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)

from mufinder.app.theme import PAPER_COLOURS
from mufinder.domain.figure_text import text_runs
from mufinder.domain.photos import MM_PER_PT, DrawnNotes, LegendEntry, PhotoLighting, Vector
from mufinder.science.photo_lighting import brightness, lamps

MM_PER_INCH = 25.4

_DEFAULT_FONTS = ["Arial", "Helvetica", "Liberation Sans"]
#: The size a font is laid out at, before scaling: large, so that nothing is rounded.
_EM_PX = 100
#: Raised and lowered text: its size, and how far its baseline moves up, in ems.
_SHIFTS = {"": (1.0, 0.0), "up": (0.65, 0.36), "down": (0.65, -0.16)}
#: The space round a line of text, so that an arrow does not touch it.
_TEXT_MARGIN_MM = 0.5
#: Legend spheres, across, in ems: the smallest drawn, and what a larger radius adds.
_LEGEND_SPHERE_EMS = (0.6, 0.7)
_LEGEND_GAP_EMS = 0.45
_LEGEND_ENTRY_GAP_EMS = 2.0
#: Between rows, so that the largest spheres do not touch.
_LEGEND_ROW_GAP_EMS = 0.3
_ARROW_LINE_PT = 0.6
_ARROW_HEAD_MM = (1.7, 1.2)
#: How long an arrow is at first, before its label is moved.
_SHORT_ARROW_MM = 2.5
#: Which way the two halves of a legend's diamond face.
_DIAMOND_FACES = ((-0.7, 0.0, 0.7), (0.7, 0.0, 0.7))
#: How far across a legend sphere its highlight is.
_SHINE = 0.4
#: How opaque each disc of a highlight is, about: too little to show by itself, and enough
#: not to be rounded away in an image.
_SHINE_STEP = 6 / 255
_SHADE_STEPS = 8


class FigureText:
    """One line of marked-up text at a size, laid out once."""

    def __init__(self, markup: str, family: str, size_pt: float, *, bold: bool = False) -> None:
        self._scale = size_pt * MM_PER_PT / _EM_PX
        self._pieces: list[tuple[float, float, QFont, str]] = []
        across = 0.0
        for run in text_runs(markup):
            size, raised = _SHIFTS[run.shift]
            font = figure_font(family, round(size * _EM_PX), italic=run.italic, bold=bold)
            self._pieces.append((across, -raised * _EM_PX, font, run.text))
            across += QFontMetricsF(font).horizontalAdvance(run.text)
        line = QFontMetricsF(figure_font(family, _EM_PX, bold=bold))
        self._ascent = line.ascent()
        self._capital = line.capHeight()
        self.width = across * self._scale
        self.height = (line.ascent() + line.descent()) * self._scale

    def paint(self, painter: QPainter, left: float, top: float, color: Vector | None) -> None:
        """Draw the text with its top left corner at a place on the page."""

        self._paint(painter, left, top + self._ascent * self._scale, color)

    def paint_beside(
        self, painter: QPainter, left: float, middle: float, color: Vector | None
    ) -> None:
        """Draw the text with its capitals centred on the height ``middle``."""

        self._paint(painter, left, middle + 0.5 * self._capital * self._scale, color)

    def _paint(self, painter: QPainter, left: float, baseline: float, color) -> None:
        painter.save()
        painter.setPen(_colour(color))
        painter.translate(left, baseline)
        painter.scale(self._scale, self._scale)
        for across, down, font, text in self._pieces:
            painter.setFont(font)
            painter.drawText(QPointF(across, down), text)
        painter.restore()


def figure_font(family: str, pixels: int, *, italic: bool = False, bold: bool = False) -> QFont:
    """The font a figure's text is drawn in; an empty ``family`` is the default."""

    font = QFont([family, *_DEFAULT_FONTS] if family else _DEFAULT_FONTS)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setPixelSize(pixels)
    font.setItalic(italic)
    font.setBold(bold)
    return font


@dataclass(frozen=True, slots=True)
class _PlacedEntry:
    entry: LegendEntry
    name: FigureText
    sphere: QRectF
    name_at: QPointF


class LegendDrawing:
    """The legend laid out: a sphere and a name for each entry."""

    def __init__(self, notes: DrawnNotes) -> None:
        em = notes.size_pt * MM_PER_PT
        self._lighting = notes.lighting
        largest = max((entry.radius for entry in notes.legend), default=1.0)
        smallest, more = _LEGEND_SPHERE_EMS
        sides = [em * (smallest + more * entry.radius / largest) for entry in notes.legend]
        names = [FigureText(entry.name, notes.font, notes.size_pt) for entry in notes.legend]
        gap = _LEGEND_GAP_EMS * em
        column = max(sides, default=0.0)
        rows = [max(side, name.height) for side, name in zip(sides, names, strict=True)]
        self._placed: list[_PlacedEntry] = []
        x = y = self.width = self.height = 0.0
        row_height = max(rows, default=0.0)
        for entry, side, name in zip(notes.legend, sides, names, strict=True):
            box = side if notes.legend_across else column
            middle = y + 0.5 * row_height
            sphere = QRectF(x + 0.5 * (box - side), middle - 0.5 * side, side, side)
            self._placed.append(_PlacedEntry(entry, name, sphere, QPointF(x + box + gap, middle)))
            self.width = max(self.width, x + box + gap + name.width)
            self.height = max(self.height, y + row_height)
            if notes.legend_across:
                x = self.width + _LEGEND_ENTRY_GAP_EMS * em
            else:
                y += row_height + _LEGEND_ROW_GAP_EMS * em

    def paint(self, painter: QPainter, left: float, top: float) -> None:
        painter.save()
        painter.translate(left, top)
        for placed in self._placed:
            _paint_atom(painter, placed.sphere, placed.entry, self._lighting)
            placed.name.paint_beside(painter, placed.name_at.x(), placed.name_at.y(), None)
        painter.restore()


def _paint_atom(
    painter: QPainter, box: QRectF, entry: LegendEntry, lighting: PhotoLighting
) -> None:
    """Draw a sphere or a diamond as the structure's atoms look, but in vectors."""

    # In the colours: a PDF leaves the painter's own opacity out of a gradient.
    colour = QColor.fromRgbF(*entry.color, entry.opacity)
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    if entry.shape == "diamond":
        centre = box.center()
        top, bottom = QPointF(centre.x(), box.top()), QPointF(centre.x(), box.bottom())
        left, right = QPointF(box.left(), centre.y()), QPointF(box.right(), centre.y())
        for corner, face in zip((left, right), _DIAMOND_FACES, strict=True):
            painter.setBrush(_shaded(colour, brightness(lighting, face)))
            painter.drawPolygon(QPolygonF([top, corner, bottom]))
    else:
        radius = 0.5 * box.width()
        x, y = lighting.light
        aside = math.hypot(x, y)
        # From the point nearest the lamp out to the edge farthest from it.
        shades = QRadialGradient(
            box.center() + radius * QPointF(x, -y), max(radius * (1.0 + aside), 1e-6)
        )
        for step in range(_SHADE_STEPS + 1):
            along = step / _SHADE_STEPS
            out = aside - along * (1.0 + aside)
            right, up = (x / aside, y / aside) if aside else (1.0, 0.0)
            normal = (out * right, out * up, math.sqrt(max(0.0, 1.0 - out * out)))
            shades.setColorAt(along, _shaded(colour, brightness(lighting, normal)))
        painter.setBrush(QBrush(shades))
        painter.drawEllipse(box)
        if lighting.highlights:
            # It is where a surface faces halfway between the lamp and the reader.
            out = math.sqrt(2.0 + 2.0 * lamps(lighting)[0].direction[2])
            centre = box.center() + radius / out * QPointF(x, -y)
            strength = min(1.0, 2.0 * lighting.highlights) * entry.opacity
            _paint_shine(painter, box, centre, _SHINE * radius, strength)
    painter.restore()


def _paint_shine(
    painter: QPainter, sphere: QRectF, centre: QPointF, radius: float, strength: float
) -> None:
    """Whiten a sphere round ``centre``, by ``strength`` there and by nothing at ``radius``.

    It is discs on top of each other, each of one opacity. Qt writes a gradient that fades
    out into a PDF as one that does not, which would paint the whole sphere white.
    """

    # Over the sphere, not past its edge, where a light from the side puts it.
    edge = QPainterPath()
    edge.addEllipse(sphere)
    steps = max(1, round(strength / _SHINE_STEP))
    below = 0.0
    for step in range(steps):
        reach = radius * (1.0 - step / steps)
        disc = QPainterPath()
        disc.addEllipse(centre, reach, reach)
        # What this disc adds to those below it to make the opacity halfway across its rim.
        whole = strength * (step + 0.5) / steps
        painter.setBrush(QColor.fromRgbF(1.0, 1.0, 1.0, (whole - below) / (1.0 - below)))
        painter.drawPath(disc.intersected(edge))
        below = whole


def paint_arrow(
    painter: QPainter, text: QRectF, atom: QPointF, atom_mm: float, color: Vector | None
) -> None:
    """Draw an arrow from a line of text to the edge of an atom ``atom_mm`` in radius.

    There is none where the text reaches the atom.
    """

    ends = arrow_ends(text, atom, atom_mm)
    if ends is None:
        return
    start, tip = ends
    dx, dy = tip.x() - start.x(), tip.y() - start.y()
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    long, wide = _ARROW_HEAD_MM
    shrink = min(1.0, 0.6 * length / long)
    long, wide = long * shrink, wide * shrink
    neck = QPointF(tip.x() - long * ux, tip.y() - long * uy)
    painter.save()
    pen = QPen(_colour(color), _ARROW_LINE_PT * MM_PER_PT)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    painter.drawLine(start, neck)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_colour(color))
    side = QPointF(-0.5 * wide * uy, 0.5 * wide * ux)
    painter.drawPolygon(QPolygonF([tip, neck + side, neck - side]))
    painter.restore()


def arrow_ends(text: QRectF, atom: QPointF, atom_mm: float) -> tuple[QPointF, QPointF] | None:
    """Where an arrow leaves the edge of ``text`` and meets the atom, on the line of centres."""

    box = text.adjusted(-_TEXT_MARGIN_MM, -_TEXT_MARGIN_MM, _TEXT_MARGIN_MM, _TEXT_MARGIN_MM)
    middle = box.center()
    dx, dy = atom.x() - middle.x(), atom.y() - middle.y()
    distance = math.hypot(dx, dy)
    if distance <= 0.0:
        return None
    ux, uy = dx / distance, dy / distance
    out = min(
        0.5 * box.width() / abs(ux) if ux else math.inf,
        0.5 * box.height() / abs(uy) if uy else math.inf,
    )
    into = distance - atom_mm
    if into - out < _TEXT_MARGIN_MM:
        return None
    return (
        QPointF(middle.x() + out * ux, middle.y() + out * uy),
        QPointF(middle.x() + into * ux, middle.y() + into * uy),
    )


def distance_for_arrow(text: QSizeF, atom_mm: float) -> float:
    """How far up and to the right of an atom a text's middle leaves room for an arrow."""

    # The line of centres leaves the text through its nearer pair of edges.
    out = min(text.width(), text.height()) + 2.0 * _TEXT_MARGIN_MM
    return atom_mm + out / math.sqrt(2.0) + _SHORT_ARROW_MM


def aligned(boxes: Sequence[QRectF], edge: str, page: QRectF) -> list[QPointF]:
    """New top left corners that line ``boxes`` up along an ``edge``.

    Several are lined up with each other, and one by itself with the page.
    ``edge`` is ``left``, ``centre``, ``right``, ``top``, ``middle`` or ``bottom``.
    """

    within = QRectF(page)
    if len(boxes) > 1:
        within = QRectF(boxes[0])
        for box in boxes[1:]:
            within = within.united(box)
    corners = []
    for box in boxes:
        left, top = box.left(), box.top()
        if edge == "left":
            left = within.left()
        elif edge == "centre":
            left = within.center().x() - 0.5 * box.width()
        elif edge == "right":
            left = within.right() - box.width()
        elif edge == "top":
            top = within.top()
        elif edge == "middle":
            top = within.center().y() - 0.5 * box.height()
        else:
            top = within.bottom() - box.height()
        corners.append(QPointF(left, top))
    return corners


def _shaded(colour: QColor, brightness: float) -> QColor:
    red, green, blue = colour.redF(), colour.greenF(), colour.blueF()
    return QColor.fromRgbF(red * brightness, green * brightness, blue * brightness, colour.alphaF())


def _colour(color: Vector | None) -> QColor:
    return QColor(PAPER_COLOURS.ink) if color is None else QColor.fromRgbF(*color)
