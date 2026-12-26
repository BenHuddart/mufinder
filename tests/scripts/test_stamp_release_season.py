"""Unit tests for ``scripts/stamp_release_season.py``."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from scripts import stamp_release_season as mod


def test_each_month_has_its_northern_hemisphere_season() -> None:
    seasons = [mod.season_of(date(2026, month, 1)) for month in range(1, 13)]

    assert seasons == (
        ["winter"] * 2 + ["spring"] * 3 + ["summer"] * 3 + ["autumn"] * 3 + ["winter"]
    )


def test_stamp_rewrites_only_the_season_of_the_real_module(tmp_path: Path) -> None:
    # The module may say "none", which the script would leave alone.
    source = mod._ASSIGNMENT.sub(
        'RELEASE_SEASON = "winter"', mod.SEASON_MODULE.read_text(encoding="utf-8")
    )
    copy = tmp_path / "release_season.py"
    copy.write_text(source, encoding="utf-8")

    assert mod.stamp(copy, date(2027, 7, 1)) == "summer"
    assert 'RELEASE_SEASON = "summer"' in copy.read_text(encoding="utf-8")
    mod.stamp(copy, date(2027, 1, 1))
    assert copy.read_text(encoding="utf-8") == source


def test_stamp_keeps_a_season_set_to_none(tmp_path: Path) -> None:
    module = tmp_path / "release_season.py"
    module.write_text('RELEASE_SEASON = "none"\n', encoding="utf-8")

    assert mod.stamp(module, date(2027, 1, 1)) == "none"
    assert module.read_text(encoding="utf-8") == 'RELEASE_SEASON = "none"\n'


def test_stamp_refuses_a_module_without_the_assignment(tmp_path: Path) -> None:
    module = tmp_path / "release_season.py"
    module.write_text("SEASON = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="found 0"):
        mod.stamp(module, date(2027, 1, 1))
