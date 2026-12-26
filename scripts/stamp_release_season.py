"""Record the season of a release in ``mufinder.release_season``.

``semantic-release version`` runs this through its ``build_command``, so each
version-bump commit carries the season of the day it was made. A season set to
``none`` by hand stays ``none``.

Usage:

    python scripts/stamp_release_season.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re

SEASON_MODULE = Path(__file__).resolve().parents[1] / "src" / "mufinder" / "release_season.py"
_ASSIGNMENT = re.compile(r'^RELEASE_SEASON = "([^"]*)"$', re.MULTILINE)
_NO_SEASON = "none"
_SEASONS = ("winter", "spring", "summer", "autumn")


def season_of(day: date) -> str:
    """Return the northern-hemisphere season of ``day``; winter is December to February."""

    return _SEASONS[day.month % 12 // 3]


def stamp(path: Path, day: date) -> str:
    """Write the season of ``day`` into the module at ``path`` and return it.

    A module that says ``none`` is left alone, and ``none`` is returned.
    """

    source = path.read_text(encoding="utf-8")
    current = _ASSIGNMENT.findall(source)
    if len(current) != 1:
        raise ValueError(f"Expected one RELEASE_SEASON assignment in {path}, found {len(current)}.")
    if current[0] == _NO_SEASON:
        return _NO_SEASON
    season = season_of(day)
    stamped = _ASSIGNMENT.sub(f'RELEASE_SEASON = "{season}"', source)
    path.write_text(stamped, encoding="utf-8", newline="\n")
    return season


if __name__ == "__main__":
    print(f"Release season: {stamp(SEASON_MODULE, date.today())}")
