"""Painting a figure's text: how large it is, and where arrows and alignment put things."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QBuffer, QIODevice, QMarginsF, QPointF, QRectF, QSize, QSizeF, Qt
from PySide6.QtGui import QColor, QImage, QPageSize, QPainter, QPdfWriter
from PySide6.QtPdf import QPdfDocument

from mufinder.app.photo_notes import (
    MM_PER_INCH,
    MM_PER_PT,
    FigureText,
    LegendDrawing,
    aligned,
    arrow_ends,
    paint_arrow,
)
from mufinder.domain.photos import LIGHTING_STYLES, DrawnNotes, LegendEntry, PhotoLighting


def _painted(paint, mm: tuple[int, int] = (40, 20), px_per_mm: int = 10) -> QImage:
    image = QImage(mm[0] * px_per_mm, mm[1] * px_per_mm, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.scale(px_per_mm, px_per_mm)
    paint(painter)
    painter.end()
    return image


def _on_white(colour: QColor) -> list[float]:
    alpha = colour.alphaF()
    return [
        255 * (1.0 - alpha) + alpha * part for part in (colour.red(), colour.green(), colour.blue())
    ]


def _ink(image: QImage, px_per_mm: int = 10) -> QRectF:
    """The box in mm round everything painted."""

    spots = [
        (x, y)
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y).alpha() > 40
    ]
    left, right = min(x for x, _y in spots), max(x for x, _y in spots) + 1
    top, bottom = min(y for _x, y in spots), max(y for _x, y in spots) + 1
    return QRectF(
        left / px_per_mm, top / px_per_mm, (right - left) / px_per_mm, (bottom - top) / px_per_mm
    )


def test_text_is_as_large_as_its_size_in_points_whatever_the_resolution(qapp) -> None:
    text = FigureText("H", "", 24.0)
    coarse, fine = (
        _ink(_painted(lambda painter: text.paint(painter, 5.0, 5.0, None), px_per_mm=px), px)
        for px in (10, 30)
    )
    # A capital is about 0.7 of the size.
    assert 0.6 < fine.height() / (24.0 * MM_PER_PT) < 0.8
    assert coarse.height() == pytest.approx(fine.height(), abs=0.15)
    assert 5.0 <= fine.left() and fine.right() <= 5.0 + text.width
    assert 5.0 <= fine.top() and fine.bottom() <= 5.0 + text.height


def test_marks_raise_lower_and_shrink_the_text(qapp) -> None:
    def ink(markup: str) -> QRectF:
        text = FigureText(markup, "", 24.0)
        return _ink(_painted(lambda painter: text.paint(painter, 5.0, 5.0, None)))

    plain, raised, lowered = ink("H"), ink("^H"), ink("_H")
    assert raised.height() < 0.8 * plain.height()
    assert raised.top() < plain.top() and raised.bottom() < plain.bottom()
    assert lowered.bottom() > plain.bottom()


def test_the_legend_is_laid_out_down_or_across(qapp) -> None:
    entries = tuple(
        LegendEntry(name, name, (1.0, 0.0, 0.0), radius, opacity, shape)
        for name, radius, opacity, shape in (
            ("Fe", 1.0, 1.0, "sphere"),
            ("O", 0.5, 0.3, "diamond"),
        )
    )
    down = LegendDrawing(DrawnNotes(legend=entries))
    across = LegendDrawing(
        DrawnNotes(legend=entries, legend_across=True, lighting=LIGHTING_STYLES["glossy"])
    )
    assert down.height > 1.8 * across.height
    assert across.width > 1.8 * down.width
    for legend in (down, across):
        ink = _ink(_painted(lambda painter, legend=legend: legend.paint(painter, 5.0, 5.0)))
        assert QRectF(4.9, 4.9, legend.width + 0.2, legend.height + 0.2).contains(ink)

    # Spheres of one size, the largest there are, stay apart in a column.
    alike = tuple(replace(entry, radius=1.0, shape="sphere") for entry in entries)
    upper, lower = (placed.sphere for placed in LegendDrawing(DrawnNotes(legend=alike))._placed)
    assert lower.top() - upper.bottom() > 0.2 * upper.height()

    image = _painted(lambda painter: down.paint(painter, 0.0, 0.0))
    # The middle of the column of spheres, a little to one side of the diamond's edge.
    middle = round(5 * 1.3 * 8 * MM_PER_PT)
    solid = image.pixelColor(middle, round(2.5 * down.height))
    faint = image.pixelColor(middle + 4, round(7.5 * down.height))
    assert (solid.alpha(), solid.red() > 200, solid.green()) == (255, True, 0)
    assert faint.alpha() == pytest.approx(0.3 * 255, abs=3)


def test_a_highlight_stays_on_its_legend_sphere(qapp) -> None:
    entries = (LegendEntry("Fe", "", (1.0, 0.0, 0.0), 1.0, 1.0, "sphere"),)

    def alphas(highlights: float) -> list[int]:
        lighting = PhotoLighting("studio", (0.98, 0.0), highlights=highlights)
        legend = LegendDrawing(DrawnNotes(size_pt=20.0, legend=entries, lighting=lighting))
        image = _painted(lambda painter: legend.paint(painter, 2.0, 2.0), px_per_mm=20)
        row = round(20 * (2.0 + 0.5 * legend.height))
        return [image.pixelColor(x, row).alpha() for x in range(image.width())]

    assert alphas(1.0) == alphas(0.0)


@pytest.mark.parametrize("style", LIGHTING_STYLES)
@pytest.mark.parametrize("opacity", [1.0, 0.4])
def test_a_legend_sphere_looks_the_same_in_a_pdf_as_in_an_image(qapp, style, opacity) -> None:
    entries = (LegendEntry("Fe", "", (0.9, 0.3, 0.1), 1.0, opacity, "sphere"),)
    legend = LegendDrawing(
        DrawnNotes(size_pt=20.0, legend=entries, lighting=LIGHTING_STYLES[style])
    )
    file = QBuffer()
    file.open(QIODevice.OpenModeFlag.ReadWrite)
    writer = QPdfWriter(file)
    writer.setPageSize(QPageSize(QSizeF(72.0, 72.0), QPageSize.Unit.Point))
    writer.setPageMargins(QMarginsF())
    painter = QPainter(writer)
    painter.scale(writer.resolution() / MM_PER_INCH, writer.resolution() / MM_PER_INCH)
    legend.paint(painter, 2.0, 2.0)
    painter.end()
    file.seek(0)
    document = QPdfDocument()
    document.load(file)
    pdf = document.render(0, QSize(508, 508))

    image = _painted(lambda painter: legend.paint(painter, 2.0, 2.0), (25, 25), px_per_mm=20)
    middle, radius = 2.0 + 0.5 * legend.height, 0.5 * 1.3 * 20.0 * MM_PER_PT
    for right in (-0.6, -0.3, 0.0, 0.3, 0.6):
        for down in (-0.6, -0.3, 0.0, 0.3, 0.6):
            spot = (
                round(20 * (2.0 + radius * (1.0 + right))),
                round(20 * (middle + radius * down)),
            )
            # Both on white paper: a PDF's page may be clear or not.
            shown, expected = (_on_white(picture.pixelColor(*spot)) for picture in (pdf, image))
            assert shown == pytest.approx(expected, abs=20)


def test_an_arrow_runs_from_the_text_to_the_atom_s_edge(qapp) -> None:
    text = QRectF(0.0, 4.0, 6.0, 2.0)
    start, tip = arrow_ends(text, QPointF(23.0, 5.0), 2.0)
    assert (start.x(), start.y()) == pytest.approx((6.5, 5.0))
    assert (tip.x(), tip.y()) == pytest.approx((21.0, 5.0))
    assert arrow_ends(text, QPointF(8.0, 5.0), 2.0) is None
    assert arrow_ends(text, text.center(), 0.1) is None

    ink = _ink(_painted(lambda painter: paint_arrow(painter, text, QPointF(23.0, 5.0), 2.0, None)))
    assert (ink.left(), ink.right()) == pytest.approx((6.5, 21.0), abs=0.2)


def test_text_is_aligned_with_the_rest_or_alone_with_the_page() -> None:
    boxes = [QRectF(5.0, 5.0, 4.0, 2.0), QRectF(20.0, 12.0, 8.0, 4.0)]
    page = QRectF(2.0, 2.0, 80.0, 60.0)

    def corners(edge: str, some=boxes) -> list[tuple[float, float]]:
        return [(corner.x(), corner.y()) for corner in aligned(some, edge, page)]

    assert corners("left") == [(5.0, 5.0), (5.0, 12.0)]
    assert corners("centre") == [(14.5, 5.0), (12.5, 12.0)]
    assert corners("right") == [(24.0, 5.0), (20.0, 12.0)]
    assert corners("top") == [(5.0, 5.0), (20.0, 5.0)]
    assert corners("middle") == [(5.0, 9.5), (20.0, 8.5)]
    assert corners("bottom") == [(5.0, 14.0), (20.0, 12.0)]
    assert corners("right", boxes[:1]) == [(78.0, 5.0)]
