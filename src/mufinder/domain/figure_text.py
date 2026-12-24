"""The markup of a figure's text: italics, superscripts and subscripts.

``^`` raises and ``_`` lowers the next character, or all of ``{…}``. ``*…*`` is italic.
A backslash before one of these characters, or before another backslash, keeps it as it
is. So ``μ^+(1)``, ``GdRu_2Si_2``, ``*P*6_{3}/*mmc*``. A mark with no end or nothing after
it is drawn as it was typed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Shift = Literal["", "up", "down"]
_SHIFTS: dict[str, Shift] = {"^": "up", "_": "down"}
_SPECIAL = "\\^_*{}"


@dataclass(frozen=True, slots=True)
class TextRun:
    """Characters drawn alike, on the line or raised or lowered from it."""

    text: str
    italic: bool = False
    shift: Shift = ""


def text_runs(markup: str) -> tuple[TextRun, ...]:
    """``markup`` as runs of characters drawn alike, in order."""

    pieces: list[tuple[str, bool, Shift]] = []
    italic = False
    at = 0
    while at < len(markup):
        character = markup[at]
        if character == "\\" and markup[at + 1 : at + 2] and markup[at + 1] in _SPECIAL:
            pieces.append((markup[at + 1], italic, ""))
            at += 2
        elif character == "*" and (italic or _closes(markup, at + 1)):
            italic = not italic
            at += 1
        elif character in _SHIFTS and at + 1 < len(markup):
            inside, after = _shifted(markup, at + 1)
            if inside:
                pieces.append((inside, italic, _SHIFTS[character]))
            else:
                pieces.append((markup[at:after], italic, ""))
            at = after
        else:
            pieces.append((character, italic, ""))
            at += 1
    runs: list[TextRun] = []
    for text, slanted, shift in pieces:
        if runs and (runs[-1].italic, runs[-1].shift) == (slanted, shift):
            runs[-1] = TextRun(runs[-1].text + text, slanted, shift)
        else:
            runs.append(TextRun(text, slanted, shift))
    return tuple(runs)


def plain_text(markup: str) -> str:
    """The characters of ``markup`` without its marks, as for a list or a screen reader."""

    return "".join(run.text for run in text_runs(markup))


def as_markup(text: str) -> str:
    """Markup that draws ``text`` just as it is."""

    return "".join(f"\\{character}" if character in _SPECIAL else character for character in text)


def _closes(markup: str, at: int) -> bool:
    """Whether an unescaped ``*`` follows from ``at`` on, with something before it."""

    start = at
    while at < len(markup):
        if markup[at] == "\\":
            at += 2
            continue
        if markup[at] == "*":
            return at > start
        at += 1
    return False


def _shifted(markup: str, at: int) -> tuple[str, int]:
    """What a ``^`` or ``_`` before ``at`` moves, and where the rest starts."""

    if markup[at] == "{":
        end = at + 1
        inside = ""
        while end < len(markup) and markup[end] != "}":
            if markup[end] == "\\" and markup[end + 1 : end + 2] and markup[end + 1] in _SPECIAL:
                end += 1
            inside += markup[end]
            end += 1
        if end < len(markup) and inside:
            return inside, end + 1
        return "", at
    if markup[at] == "\\" and markup[at + 1 : at + 2]:
        return markup[at + 1], at + 2
    return markup[at], at + 1
