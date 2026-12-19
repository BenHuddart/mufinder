"""Checks of shown text against ``docs/ui_text.rst``, shared by the tests that read titles."""

from __future__ import annotations

import re

#: Words that keep their capitals in a title or control label wherever they stand:
#: proper nouns. Acronyms (``UEP``, ``CASTEP``) and single capitals (``K-point``)
#: pass without a listing.
TITLE_PROPER_NOUNS = (
    "MuFinder",
    "Qt",
    "Hubbard",
    "Gaussian",
    "Fourier",
    "Hessian",
    "Wyckoff",
    "Cartesian",
    "Markdown",
)

#: Mathematical and physical symbols that start with a capital and a small letter
#: and keep their exact spelling in table headers, plot labels and controls.
TITLE_SYMBOLS = ("Bx", "By", "Bz", "Re", "Im", "Ha")

#: The page and panel names ``docs/ui_text.rst`` allows a title or control label
#: to keep capitalised when naming the page or panel. The other pages are left
#: out on purpose: ``Muon Sites``, ``K-Point Grid``, ``Analysis`` and ``Journal``
#: would let ``Export Muon Sites CIF``, ``Add K-Point Grid``, ``Delete Analysis…``
#: and ``Export Journal`` pass, where the words name things, not pages.
TITLE_PAGE_NAMES = (
    "Hyperfine Coupling",
    "Magnetic Fields",
    "Quantum Corrections",
    "Energy Barriers",
    "Job Dashboard",
)

#: Phrases in buttons and menus that name a workflow page rather than a thing,
#: checked when ``controls=True``.
UI_CONTROL_PHRASES = (
    "Open Cutoff Energy",
    "Open K-Point Grid",
    "Go to Muon Sites",
    "Change on Muon Sites",
    "Open in Analysis",
    "Go to Analysis",
    "Go to Local fields",
    "Open Journal",
)


def shown_text(text: str) -> str:
    """Return menu or action text as Qt shows it: ``&`` mnemonic markers dropped, ``&&`` as ``&``."""

    return re.sub(r"&(.)", r"\1", text)


def filter_descriptions(filter_text: str) -> list[str]:
    """Return the human-readable descriptions from a Qt file-dialog filter string.

    A filter string such as ``"JSON files (*.json);;All files (*)"`` separates
    entries with ``;;`` and puts glob patterns in parentheses; each entry's
    description is checked as its own sentence-case label.
    """

    descriptions: list[str] = []
    for entry in filter_text.split(";;"):
        description = re.sub(r"\s*\([^)]*\*[^)]*\)", "", entry).strip()
        if description:
            descriptions.append(description)
    return descriptions


def title_case_words(title: str, *, pages: bool = True, controls: bool = False) -> list[str]:
    """Return the words of ``title`` after its first that break sentence case.

    A word breaks it when it starts with a capital followed by a small letter
    (``Parameters``, the ``Point`` of ``K-Point``), unless it is part of one of
    ``TITLE_PROPER_NOUNS`` (or its plural), ``TITLE_SYMBOLS``, a single-quoted
    option or control name (``'Auto'``, ``'Muon constraint'``), or, with
    ``pages``, of ``TITLE_PAGE_NAMES``. Pass ``pages=False`` for a title that
    names what it works on and never a page, such as a parameter dialog's. Pass
    ``controls=True`` for menu entries, buttons, tabs, group boxes, headers,
    plot labels and filters, which strips single-``&`` mnemonics via
    :func:`shown_text` and accepts ``UI_CONTROL_PHRASES`` and ``Setup >`` menu
    paths. ``{}`` stands for a value filled in when the text is shown and counts
    as a word.
    """

    text = shown_text(title) if controls else title
    text = re.sub(r"(?<!\w)'[^']+'(?!\w)", "x", text)
    if controls:
        text = re.sub(r"\bSetup\s*>", "x >", text)
        for phrase in UI_CONTROL_PHRASES:
            text = re.sub(rf"\b{re.escape(phrase)}\b", "x", text)
    for phrase in TITLE_PROPER_NOUNS:
        # A proper noun keeps its capital in the plural (``Hessians``).
        text = re.sub(rf"\b{re.escape(phrase)}s?\b", "x", text)
    for symbol in TITLE_SYMBOLS:
        text = re.sub(rf"\b{re.escape(symbol)}\b", "x", text)
    for phrase in TITLE_PAGE_NAMES if pages else ():
        text = re.sub(rf"\b{re.escape(phrase)}\b", "x", text)
    words = re.findall(r"[A-Za-z]+|\{\}", text)
    return [word for word in words[1:] if re.fullmatch(r"[A-Z][a-z]\w*", word)]
