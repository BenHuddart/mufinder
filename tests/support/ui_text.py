"""Checks of shown text against ``docs/ui_text.rst``, shared by the tests that read titles."""

from __future__ import annotations

import re

#: Words that keep their capitals in a title: proper nouns, and the page names
#: ``docs/ui_text.rst`` lists, which a title may use to name the page. Acronyms
#: (``UEP``, ``CASTEP``) and single capitals (``K-point``) pass without a listing.
#: The other pages are left out on purpose: the navigator's ``Muon Sites`` and
#: ``K-Point Grid`` would let ``Export Muon Sites CIF`` and ``Add K-Point Grid``
#: pass, where the words name things, not pages. A title that names one of those
#: pages adds it here.
TITLE_PROPER_NOUNS = (
    "MuFinder",
    "Qt",
    "Hubbard",
    "Gaussian",
    "Magnetic Fields",
    "Quantum Corrections",
    "Energy Barriers",
)


def title_case_words(title: str) -> list[str]:
    """Return the words of ``title`` after its first that break sentence case.

    A word breaks it when it starts with a capital followed by a small letter
    (``Parameters``, the ``Point`` of ``K-Point``), unless it is part of one of
    ``TITLE_PROPER_NOUNS``. ``{}`` stands for a value filled in when the title
    is shown and counts as a word.
    """

    text = title
    for phrase in TITLE_PROPER_NOUNS:
        text = re.sub(rf"\b{re.escape(phrase)}\b", "x", text)
    words = re.findall(r"[A-Za-z]+|\{\}", text)
    return [word for word in words[1:] if re.fullmatch(r"[A-Z][a-z]\w*", word)]
