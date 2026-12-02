"""Checks of shown text against ``docs/ui_text.rst``, shared by the tests that read titles."""

from __future__ import annotations

import re

#: Words that keep their capitals in a title wherever they stand: proper nouns.
#: Acronyms (``UEP``, ``CASTEP``) and single capitals (``K-point``) pass without
#: a listing.
TITLE_PROPER_NOUNS = ("MuFinder", "Qt", "Hubbard", "Gaussian")

#: The page names ``docs/ui_text.rst`` lists, which a title may use to name the
#: page. The other pages are left out on purpose: the navigator's ``Muon Sites``
#: and ``K-Point Grid`` would let ``Export Muon Sites CIF`` and ``Add K-Point
#: Grid`` pass, where the words name things, not pages. A title that names one
#: of those pages adds it here.
TITLE_PAGE_NAMES = ("Magnetic Fields", "Quantum Corrections", "Energy Barriers")


def title_case_words(title: str, *, pages: bool = True) -> list[str]:
    """Return the words of ``title`` after its first that break sentence case.

    A word breaks it when it starts with a capital followed by a small letter
    (``Parameters``, the ``Point`` of ``K-Point``), unless it is part of one of
    ``TITLE_PROPER_NOUNS`` or, with ``pages``, of ``TITLE_PAGE_NAMES``. Pass
    ``pages=False`` for a title that names what it works on and never a page,
    such as a parameter dialog's. ``{}`` stands for a value filled in when the
    title is shown and counts as a word.
    """

    text = title
    for phrase in (*TITLE_PROPER_NOUNS, *(TITLE_PAGE_NAMES if pages else ())):
        text = re.sub(rf"\b{re.escape(phrase)}\b", "x", text)
    words = re.findall(r"[A-Za-z]+|\{\}", text)
    return [word for word in words[1:] if re.fullmatch(r"[A-Z][a-z]\w*", word)]
