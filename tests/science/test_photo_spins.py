"""Where the spin arrows of a figure lie, and what colour they are."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mufinder.domain.photos import AtomKey, AtomStyle, PhotoEdits, PhotoScene, SpinStyle
from mufinder.science.photo_scene import drawing, extent_mm, looking_from
from mufinder.science.photo_spins import default_spin_length, spin_groups
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit

_CUBE = ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0))
_RED = (1.0, 0.0, 0.0)


def _spins(*spins, symbol="Fe") -> PhotoScene:
    return PhotoScene(
        tuple(
            photo_atom(
                symbol, (2.0 * n, 5.0, 5.0), radius=1.0, key=AtomKey(f"#{n} {symbol}"), spin=spin
            )
            for n, spin in enumerate(spins, start=1)
        ),
        _CUBE,
    )


def test_an_arrow_goes_through_its_atom_as_long_as_its_spin() -> None:
    scene = _spins((0.0, 0.0, 2.0), None, (0.0, 0.0, -1.0))
    edits = PhotoEdits(spins=SpinStyle(length=1.5), groups={"Fe": AtomStyle(opacity=0.5)})
    up, down = drawing(scene, edits).arrows
    assert (up.start, up.end) == ((2.0, 5.0, 3.5), (2.0, 5.0, 6.5))
    assert (down.start, down.end) == ((6.0, 5.0, 5.75), (6.0, 5.0, 4.25))
    assert up.start[2] < up.neck[2] < up.end[2]
    assert (up.against, down.against, up.opacity) == (False, True, 0.5)


def test_without_a_length_the_longest_arrow_reaches_out_of_its_atom() -> None:
    scene = _spins((0.0, 0.0, 0.5), (0.0, 0.0, 4.0))
    assert default_spin_length(scene) * 4.0 == pytest.approx(3.4)
    assert default_spin_length(_spins(None)) == 1.0
    assert drawing(_spins(None), PhotoEdits()).arrows == ()


@pytest.mark.parametrize(
    ("spins", "against"),
    [
        # In the plane the axis is the spins' own, not z, which rounding would decide on.
        (((2.0, 0.0, 1e-17), (-2.0, 0.0, -1e-17)), [False, True]),
        (((-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)), [True, False]),
        # One across the axis is not against it.
        (((0.0, 0.0, 2.0), (0.0, 1.0, 0.0), (0.0, 0.0, -2.0)), [False, False, True]),
    ],
)
def test_spins_are_coloured_by_the_axis_they_lie_along(spins, against) -> None:
    arrows = drawing(_spins(*spins), PhotoEdits(spins=SpinStyle(color=_RED))).arrows
    assert [arrow.against for arrow in arrows] == against
    assert [arrow.color for arrow in arrows] == [None if a else _RED for a in against]
    one = PhotoEdits(spins=SpinStyle(split=False, color=_RED))
    assert {arrow.color for arrow in drawing(_spins(*spins), one).arrows} == {_RED}


def test_arrows_show_for_the_groups_and_atoms_that_do() -> None:
    iron, oxygen = _spins((0.0, 0.0, 2.0)), _spins(None, (0.0, 0.0, 0.1), symbol="O")
    scene = replace(iron, atoms=(*iron.atoms, *oxygen.atoms))
    assert spin_groups(scene) == ["Fe", "O"]
    assert len(drawing(scene, PhotoEdits()).arrows) == 2
    for edits in (
        PhotoEdits(spins=SpinStyle(left_out=frozenset({"O"}))),
        PhotoEdits(hidden_atoms=frozenset({oxygen.atoms[1].key})),
    ):
        assert len(drawing(scene, edits).arrows) == 1
    assert drawing(scene, PhotoEdits(show_spins=False)).arrows == ()


def test_the_page_takes_in_the_arrows() -> None:
    scene = _spins((0.0, 0.0, 2.0))
    edits = PhotoEdits(show_cell=False, spins=SpinStyle(length=8.0))
    camera = replace(looking_from((1, 0, 0), (0, 0, 1)), focus=(5.0, 5.0, 5.0), mm_per_ang=1.0)
    _across, (below, above) = extent_mm(camera, drawing(scene, edits))
    assert (below, above) == pytest.approx((-8.22, 8.22))
