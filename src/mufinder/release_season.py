"""The season this version of MuFinder was released in, which its decorations follow.

``scripts/stamp_release_season.py`` rewrites ``RELEASE_SEASON`` in every version-bump
commit. Nothing reads the user's clock, so decorations out of season show that an
installation is out of date.
"""

from __future__ import annotations

#: ``winter``, ``spring``, ``summer`` or ``autumn``, in the northern hemisphere.
RELEASE_SEASON = "winter"
