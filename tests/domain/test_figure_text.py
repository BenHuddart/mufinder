"""The markup of a figure's text."""

from __future__ import annotations

import pytest

from mufinder.domain.figure_text import TextRun, as_markup, plain_text, text_runs

pytestmark = pytest.mark.unit


def _runs(markup: str) -> list[tuple[str, str]]:
    """Each run's text and how it is drawn: ``i`` slanted, and ``^`` or ``_`` moved."""

    marks = {"": "", "up": "^", "down": "_"}
    return [(run.text, "i" * run.italic + marks[run.shift]) for run in text_runs(markup)]


@pytest.mark.parametrize(
    ("markup", "runs"),
    [
        ("", []),
        ("Fe site", [("Fe site", "")]),
        ("μ^+(1)", [("μ", ""), ("+", "^"), ("(1)", "")]),
        ("GdRu_2Si_2", [("GdRu", ""), ("2", "_"), ("Si", ""), ("2", "_")]),
        ("*P*6_{3}/*mmc*", [("P", "i"), ("6", ""), ("3", "_"), ("/", ""), ("mmc", "i")]),
        ("*T_N* = 45", [("T", "i"), ("N", "i_"), (" = 45", "")]),
        ("a^{2+}_b", [("a", ""), ("2+", "^"), ("b", "_")]),
        (r"a\_b\*c\\ \q", [("a_b*c\\ \\q", "")]),
        (r"x^\^", [("x", ""), ("^", "^")]),
        (r"x^{a\}b}", [("x", ""), ("a}b", "^")]),
        # One button after another puts marks inside braces, or braces inside marks.
        ("T_{*N*}", [("T", ""), ("N", "i_")]),
        ("*T_{N}*x", [("T", "i"), ("N", "i_"), ("x", "")]),
        ("a^{b_{c}d}e", [("a", ""), ("b", "^"), ("c", "_"), ("d", "^"), ("e", "")]),
        ("*a^{*}b", [("*a", ""), ("*", "^"), ("b", "")]),
        # Marks with nothing to act on stay as typed.
        ("x^", [("x^", "")]),
        ("x^{2", [("x^{2", "")]),
        ("x^{}", [("x^{}", "")]),
        ("5 * 3", [("5 * 3", "")]),
        ("**", [("**", "")]),
        ("a\\", [("a\\", "")]),
    ],
)
def test_marks_move_and_slant_what_they_should(markup, runs) -> None:
    assert _runs(markup) == runs


@pytest.mark.parametrize("text", ["Fe", "a_b^c*d*{e}", "back\\slash", "\\*", ""])
def test_any_text_can_be_drawn_as_it_is(text) -> None:
    assert plain_text(as_markup(text)) == text
    assert text_runs(as_markup(text)) == ((TextRun(text),) if text else ())
