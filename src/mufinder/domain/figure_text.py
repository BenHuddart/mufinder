"""The markup of a figure's text: italics, superscripts and subscripts.

``^`` raises and ``_`` lowers the next character, or all of ``{…}``. ``*…*`` is italic.
A backslash before one of these characters, or before another backslash, keeps it as it
is. Marks work inside braces too. So ``μ^+(1)``, ``GdRu_2Si_2``, ``*P*6_{3}/*mmc*``. A mark with no end or nothing after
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

    runs: list[TextRun] = []
    for text, italic, shift in _pieces(markup, italic=False, shift=""):
        if runs and (runs[-1].italic, runs[-1].shift) == (italic, shift):
            runs[-1] = TextRun(runs[-1].text + text, italic, shift)
        else:
            runs.append(TextRun(text, italic, shift))
    return tuple(runs)


def _pieces(markup: str, *, italic: bool, shift: Shift) -> list[tuple[str, bool, Shift]]:
    """The characters of ``markup`` with how each is drawn, starting out as given.

    A mark within the braces of another goes before it.
    """

    pieces: list[tuple[str, bool, Shift]] = []
    slanted = False
    at = 0
    while at < len(markup):
        character = markup[at]
        if character == "*" and (slanted or _closes(markup, at + 1)):
            slanted = not slanted
            at += 1
        elif character in _SHIFTS and at + 1 < len(markup):
            after = _after_group(markup, at + 1)
            inside = markup[at + 2 : after - 1] if markup[at + 1] == "{" else markup[at + 1 : after]
            if after == at + 1:
                # A brace with no end, or nothing in it.
                pieces.append((character, italic or slanted, shift))
            else:
                pieces += _pieces(inside, italic=italic or slanted, shift=_SHIFTS[character])
            at = max(after, at + 1)
        else:
            after = _after_character(markup, at)
            pieces.append((markup[after - 1], italic or slanted, shift))
            at = after
    return pieces


def plain_text(markup: str) -> str:
    """The characters of ``markup`` without its marks, as for a list or a screen reader."""

    return "".join(run.text for run in text_runs(markup))


def as_markup(text: str) -> str:
    """Markup that draws ``text`` just as it is."""

    return "".join(f"\\{character}" if character in _SPECIAL else character for character in text)


def _closes(markup: str, at: int) -> bool:
    """Whether a ``*`` outside any braces follows from ``at`` on, with something before it."""

    start = at
    while at < len(markup):
        if markup[at] == "*":
            return at > start
        if markup[at] in _SHIFTS and at + 1 < len(markup):
            at = max(_after_group(markup, at + 1), at + 1)
        else:
            at = _after_character(markup, at)
    return False


def _after_character(markup: str, at: int) -> int:
    """Where the character at ``at`` ends, with the backslash before it if it has one."""

    return at + 2 if markup[at] == "\\" and markup[at + 1 : at + 2] in tuple(_SPECIAL) else at + 1


def _after_group(markup: str, at: int) -> int:
    """Where what a ``^`` or ``_`` before ``at`` moves ends, or ``at`` if it moves nothing."""

    if markup[at] != "{":
        return _after_character(markup, at)
    depth = 0
    place = at
    while place < len(markup):
        depth += {"{": 1, "}": -1}.get(markup[place], 0)
        place = _after_character(markup, place)
        if depth == 0:
            return place if place > at + 2 else at
    return at
