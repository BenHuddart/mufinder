"""Tests for reusable math rendering widgets."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel

import matplotlib as mpl

from mufinder.app.math_label import MathLabel, _render_png
from mufinder.app.plot_canvas import create_plot_canvas


def test_math_label_renders_valid_expression_to_pixmap(qapp) -> None:
    widget = MathLabel(r"\alpha = \frac{a}{b}", display_mode=True)

    rendered_lines = widget.findChildren(QLabel, "mathRenderedLine")
    fallback_lines = widget.findChildren(QLabel, "mathFallbackLine")

    assert widget.math() == r"\alpha = \frac{a}{b}"
    assert rendered_lines
    assert not fallback_lines
    assert widget.sizeHint().height() > 0
    assert rendered_lines[0].pixmap() is not None


def test_math_label_falls_back_to_plain_text_for_invalid_expression(qapp) -> None:
    widget = MathLabel(r"\notacommand{", display_mode=True)

    rendered_lines = widget.findChildren(QLabel, "mathRenderedLine")
    fallback_lines = widget.findChildren(QLabel, "mathFallbackLine")

    assert not rendered_lines
    assert len(fallback_lines) == 1
    assert fallback_lines[0].text() == r"\notacommand{"


def test_an_equation_looks_the_same_once_a_plot_has_been_drawn(qapp) -> None:
    expression = r"\int \langle x \rangle"
    _render_png.cache_clear()
    with mpl.rc_context({"font.family": "serif", "mathtext.fontset": "stix"}):
        before = _render_png(expression, True, "#000000", 100)
    create_plot_canvas(figsize=(4.0, 3.0))
    _render_png.cache_clear()

    assert before is not None
    assert _render_png(expression, True, "#000000", 100) == before
