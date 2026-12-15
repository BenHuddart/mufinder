"""The symmetry copies of a hop that the Energy Barriers viewer draws.

Each copy is checked against an enumeration that does not use the symmetry
operations: in a simple cubic host with a muon at each cube centre, every hop
between neighbouring cube centres is a copy of every other, so the copies of one
are all the others whose ends lie in the cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np
import pytest

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import Structure
from mufinder.science.energy_barriers import hop_symmetry_copies
from mufinder.science.supercell import build_supercell_structure
from tests.support.structures import host_structure, relaxed_muon_supercell, rigidly_drifted

_A = 3.0
_TOL = 1e-4


def _iron(**properties) -> Structure:
    """Simple cubic Fe, one atom at the corner of a 3 Å cube."""

    return host_structure(
        label="Fe", lattice=_A, species=("Fe",), positions=((0.0, 0.0, 0.0),), properties=properties
    )


def _stripes() -> Structure:
    """The Fe spins alternate along a and repeat along b and c."""

    return _iron(atomic_spins=[2.0], propagation_vector=[0.5, 0.0, 0.0])


def _copies(host: Structure, frame: Structure, start, end, **kwargs) -> set[tuple[float, ...]]:
    copies = hop_symmetry_copies(
        pristine_structure=host,
        frame_structure=frame,
        start_fractional=start,
        end_fractional=end,
        **kwargs,
    )
    return {
        _key(np.asarray(start) @ _lattice(frame), np.asarray(end) @ _lattice(frame))
        for start, end in copies
    }


def _lattice(structure: Structure) -> np.ndarray:
    return np.asarray(structure.lattice_vectors, dtype=float)


def _key(start: Sequence[float], end: Sequence[float]) -> tuple[float, ...]:
    return tuple(round(float(value), 6) + 0.0 for value in (*start, *end))


def _cube_centre_hops(frame: Structure) -> set[tuple[float, ...]]:
    """Every hop between neighbouring cube centres with both ends in ``frame``'s cell (Å)."""

    lattice = _lattice(frame)
    inverse = np.linalg.inv(lattice)
    span = int(np.ceil(np.abs(lattice).sum() / _A)) + 1
    centres = [
        (np.asarray(index, dtype=float) + 0.5) * _A
        for index in product(range(-span, span + 1), repeat=3)
    ]

    def inside(point: np.ndarray) -> bool:
        fractional = point @ inverse
        return bool(np.all(fractional >= -_TOL) and np.all(fractional <= 1.0 + _TOL))

    steps = [sign * _A * np.eye(3)[axis] for axis in range(3) for sign in (1.0, -1.0)]
    return {
        _key(centre, centre + step)
        for centre in centres
        if inside(centre)
        for step in steps
        if inside(centre + step)
    }


def _cartesian_key(frame: Structure, start, end) -> tuple[float, ...]:
    return _key(np.asarray(start) @ _lattice(frame), np.asarray(end) @ _lattice(frame))


def test_the_copies_are_every_other_hop_of_its_kind_in_the_cell() -> None:
    host = _iron()
    frame = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.5, 0.5))
    start, end = (0.25, 0.25, 0.25), (0.75, 0.25, 0.25)

    copies = _copies(host, frame, start, end)

    expected = _cube_centre_hops(frame) - {_cartesian_key(frame, start, end)}
    # Four starts along each of the six directions.
    assert len(expected) == 23
    assert copies == expected


def test_a_reversed_hop_is_a_copy_only_when_an_operation_maps_the_hop_onto_it() -> None:
    host = _iron()
    frame = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.5, 0.5))

    # Inversion through the hop's midpoint reverses a hop between cube centres.
    forward = _copies(host, frame, (0.25, 0.25, 0.25), (0.75, 0.25, 0.25))
    assert _cartesian_key(frame, (0.75, 0.25, 0.25), (0.25, 0.25, 0.25)) in forward

    # From a cube centre to a face centre: no operation takes a face centre to a
    # cube centre, so no copy runs the other way.
    start, end = (0.25, 0.25, 0.25), (0.25, 0.25, 0.5)
    copies = _copies(host, frame, start, end)

    assert copies
    for copy in copies:
        start_cell, end_cell = np.asarray(copy[:3]) / _A % 1.0, np.asarray(copy[3:]) / _A % 1.0
        assert np.allclose(start_cell, 0.5)
        assert np.isclose(np.abs(end_cell - 0.5), 0.5).sum() == 1
    assert _cartesian_key(frame, end, start) not in copies


def test_a_hop_across_the_cell_face_has_every_hop_of_its_kind_inside_as_a_copy() -> None:
    host = _iron()
    frame = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.5, 0.5))

    copies = _copies(host, frame, (0.75, 0.25, 0.25), (1.25, 0.25, 0.25))

    # The hop itself leaves the cell, so none of the hops inside is left out.
    assert copies == _cube_centre_hops(frame)
    assert len(copies) == 24


def test_the_copies_in_a_skew_supercell_are_the_hops_inside_its_cell() -> None:
    host = _iron()
    # A face-centred cell: skew, but with every cubic operation.
    matrix = [[0, 2, 2], [2, 0, 2], [2, 2, 0]]
    supercell, _spins = build_supercell_structure(host, matrix)
    lattice = _lattice(supercell)
    centre = np.asarray([0.5, 0.5, 0.5]) * _A
    muon = (centre @ np.linalg.inv(lattice)).tolist()
    frame = Structure(
        label="skew",
        lattice_vectors=supercell.lattice_vectors,
        species=[*supercell.species, "H:mu"],
        fractional_positions=[*supercell.fractional_positions, muon],
        parent_structure_id=host.id,
    )
    end = ((centre + [0.0, _A, 0.0]) @ np.linalg.inv(lattice)).tolist()

    copies = _copies(host, frame, muon, end)

    expected = _cube_centre_hops(frame) - {_cartesian_key(frame, muon, end)}
    assert len(expected) > 10
    assert copies == expected


@pytest.mark.parametrize("charge_state", [POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE])
def test_the_spins_leave_fewer_copies_than_the_crystal(charge_state: str) -> None:
    plain, stripes = _iron(), _stripes()
    start, end = (0.25, 0.25, 0.25), (0.25, 0.75, 0.25)

    crystal = _copies(
        plain,
        relaxed_muon_supercell(plain, (2, 2, 2), (0.5, 0.5, 0.5)),
        start,
        end,
        charge_state=charge_state,
    )
    magnetic = _copies(
        stripes,
        relaxed_muon_supercell(stripes, (2, 2, 2), (0.5, 0.5, 0.5)),
        start,
        end,
        charge_state=charge_state,
    )

    assert len(crystal) == 23
    # The operations that turn a into b are lost: only the hops along b and c remain.
    assert len(magnetic) == 15
    assert magnetic < crystal


def test_a_muonium_hop_keeps_only_the_copies_with_the_same_spins_round_it() -> None:
    stripes = _stripes()
    frame = relaxed_muon_supercell(stripes, (2, 2, 2), (0.5, 0.5, 0.5))
    # Across the Fe plane at x = 0: every hop along a inside the cell crosses the
    # plane at x = 1/2, whose spins are reversed.
    start, end = (0.75, 0.25, 0.25), (1.25, 0.25, 0.25)

    positive = _copies(stripes, frame, start, end, charge_state=POSITIVE_MUON_CHARGE_STATE)
    muonium = _copies(stripes, frame, start, end, charge_state=MUONIUM_CHARGE_STATE)

    assert len(positive) == 8
    assert muonium == set()


def test_a_drifted_cell_gives_the_same_copies_moved_with_it() -> None:
    host = _iron()
    frame = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.5, 0.5))
    drift_ang = np.asarray([0.05, -0.03, 0.02])
    drifted = rigidly_drifted(frame, tuple(drift_ang))
    shift = drift_ang @ np.linalg.inv(_lattice(frame))
    start, end = np.asarray([0.25, 0.25, 0.25]), np.asarray([0.25, 0.25, 0.75])

    plain = _copies(host, frame, start, end)
    moved = _copies(host, drifted, start + shift, end + shift)

    assert len(plain) == 23
    assert moved == {
        _key(np.asarray(copy[:3]) + drift_ang, np.asarray(copy[3:]) + drift_ang) for copy in plain
    }


def test_a_host_without_a_detectable_symmetry_has_no_copies(monkeypatch) -> None:
    from mufinder.science import energy_barriers as eb

    host = _iron()
    frame = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.5, 0.5))
    monkeypatch.setattr(eb, "hop_symmetry_operations", lambda *args, **kwargs: None)

    assert _copies(host, frame, (0.25, 0.25, 0.25), (0.75, 0.25, 0.25)) == set()


def test_a_copy_within_the_tolerance_of_the_hop_is_the_hop() -> None:
    host = _iron()
    frame = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.5, 0.5))
    # The mirror at x = 1/2 moves each end by 8e-5, inside the 1e-4 tolerance, but
    # turns the hop round, changing its step by twice that.
    start, end = (0.50004, 0.25, 0.25), (0.49996, 0.25, 0.25)

    copies = hop_symmetry_copies(
        pristine_structure=host, frame_structure=frame, start_fractional=start, end_fractional=end
    )

    assert copies
    assert not any(
        np.allclose(copy_start, start, atol=1e-3) and np.allclose(copy_end, end, atol=1e-3)
        for copy_start, copy_end in copies
    )
