"""Tests for pairing a relaxed muon supercell with its pristine host."""

from __future__ import annotations

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science.lattice import nearest_image_distance
from mufinder.science.muon_distortion import (
    MuonDistortionError,
    equivalent_site_distortion,
    host_centroid_shift_fractional,
    host_frame_muon_fractional,
    map_muon_distortion,
    geometric_median,
    rigid_host_drift_median_supercell_fractional,
    rigid_host_drift_supercell_fractional,
)
from tests.support.structures import (
    HEXAGONAL_REPEATS,
    HEXAGONAL_THREEFOLD,
    hexagonal_cell_relaxed_everywhere,
    host_operation_image,
    host_structure,
    relaxed_muon_supercell,
    rigidly_drifted,
)
from tests.support.symmetry_hosts import cof2_host, rutile_host

_IRON = host_structure(label="Fe", lattice=3.0, species=("Fe",), positions=((0.0, 0.0, 0.0),))
_SITE = (0.5, 0.0, 0.0)


def test_undisplaced_supercell_pairs_every_atom_with_zero_displacement() -> None:
    distortion = map_muon_distortion(_IRON, relaxed_muon_supercell(_IRON, (3, 3, 3), _SITE), _SITE)

    assert distortion.supercell_matrix == ((3, 0, 0), (0, 3, 0), (0, 0, 3))
    assert len(distortion.symbols) == 27
    assert distortion.muon_fractional == pytest.approx(_SITE)
    assert distortion.muon_offset_ang == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(distortion.displacements, 0.0, atol=1e-12)
    # Every ion sits within the correction cell centred on the muon.
    assert np.max(np.abs(distortion.pristine_vectors)) <= 4.5 + 1e-9


def test_displaced_atom_keeps_its_pristine_site_and_lattice_offset() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (3, 3, 3), _SITE, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)})

    distortion = map_muon_distortion(_IRON, relaxed, _SITE)

    moved = np.flatnonzero(np.linalg.norm(distortion.displacements, axis=1) > 1e-9)
    assert moved.size == 1
    row = int(moved[0])
    assert distortion.atom_indices[row] == 0
    assert distortion.cell_offsets[row] == pytest.approx((1.0, 0.0, 0.0))
    assert distortion.pristine_vectors[row] == pytest.approx((1.5, 0.0, 0.0))
    assert distortion.displacements[row] == pytest.approx((0.1, 0.0, 0.0))


def test_rigid_drift_of_the_relaxed_cell_cancels() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE)
    drift = np.array([0.02, -0.01, 0.015])
    drifted = Structure(
        label="drifted",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row) + drift, 1.0)) for row in relaxed.fractional_positions
        ],
        parent_structure_id=_IRON.id,
    )

    distortion = map_muon_distortion(_IRON, drifted, _SITE)

    np.testing.assert_allclose(distortion.displacements, 0.0, atol=1e-9)
    # Rigid cell drift is removed from the host frame before measuring muon_offset_ang,
    # while raw and host-frame coordinates and the centroid shift are all retained.
    assert distortion.muon_offset_ang == pytest.approx(0.0, abs=1e-12)
    assert distortion.host_centroid_shift_fractional == pytest.approx(tuple(drift * 2.0), abs=1e-12)
    assert distortion.host_frame_muon_fractional == pytest.approx(_SITE, abs=1e-12)
    assert distortion.raw_muon_fractional == pytest.approx(
        tuple(np.mod(np.asarray(_SITE) + drift * 2.0, 1.0)), abs=1e-12
    )


def test_mapping_ignores_atom_order() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE, {(0.0, 0.0, 0.0): (-0.05, 0.02, 0.0)})
    order = [5, 2, 7, 0, 3, 6, 1, 4, 8]
    shuffled = Structure(
        label="shuffled",
        lattice_vectors=relaxed.lattice_vectors,
        species=[relaxed.species[index] for index in order],
        fractional_positions=[relaxed.fractional_positions[index] for index in order],
        parent_structure_id=_IRON.id,
    )

    expected = map_muon_distortion(_IRON, relaxed, _SITE)
    result = map_muon_distortion(_IRON, shuffled, _SITE)

    def _by_site(distortion):
        return sorted(
            (tuple(np.round(p, 6)), tuple(np.round(d, 6)))
            for p, d in zip(distortion.pristine_vectors, distortion.displacements)
        )

    assert _by_site(result) == _by_site(expected)


def test_site_far_from_the_relaxed_muon_is_rejected() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE)

    with pytest.raises(MuonDistortionError, match="1.500 Å from the muon"):
        map_muon_distortion(_IRON, relaxed, (0.0, 0.0, 0.0))


def test_lattice_translation_of_the_site_is_accepted() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), (1.5, 1.0, 0.0))

    distortion = map_muon_distortion(_IRON, relaxed, _SITE)

    assert distortion.muon_offset_ang == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(distortion.displacements, 0.0, atol=1e-12)


@pytest.mark.parametrize(("y", "home_y"), [(-1e-7, 0.0), (-5e-6, 1.0 - 5e-6), (1.0 - 1e-12, 0.0)])
def test_site_just_below_a_cell_face_matches_the_relaxed_muon(y, home_y) -> None:
    # Within 1e-6 below 1 a coordinate is taken as 0; either way the site matches.
    relaxed = relaxed_muon_supercell(_IRON, (3, 3, 3), _SITE)

    distortion = map_muon_distortion(_IRON, relaxed, (0.5, y, 0.0))

    assert distortion.muon_offset_ang == pytest.approx(0.0, abs=3.0 * 5e-6 + 1e-12)
    assert distortion.muon_fractional == pytest.approx((0.5, home_y, 0.0), abs=1e-12)


@pytest.mark.parametrize(
    ("species", "message"),
    [
        (
            ("Fe", "Fe", "Fe", "Fe", "Fe", "Fe", "Fe", "O"),
            "Pristine structure has no atoms of species 'O'",
        ),
        (("Fe",) * 7, "has 7 Fe atom"),
    ],
    ids=["foreign-species", "missing-atom"],
)
def test_composition_must_match_the_pristine_supercell(species, message) -> None:
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE)
    host_rows = list(range(len(species)))
    altered = Structure(
        label="altered",
        lattice_vectors=relaxed.lattice_vectors,
        species=[*species, "H:mu"],
        fractional_positions=[relaxed.fractional_positions[index] for index in host_rows]
        + [relaxed.fractional_positions[-1]],
        parent_structure_id=_IRON.id,
    )

    with pytest.raises(MuonDistortionError, match=message):
        map_muon_distortion(_IRON, altered, _SITE)


def test_two_atoms_on_one_pristine_site_are_rejected() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE)
    positions = [list(row) for row in relaxed.fractional_positions]
    positions[1] = list(positions[0])
    collided = Structure(
        label="collided",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=positions,
        parent_structure_id=_IRON.id,
    )

    with pytest.raises(MuonDistortionError, match="not one-to-one"):
        map_muon_distortion(_IRON, collided, _SITE)


def test_unrelated_cell_is_rejected() -> None:
    relaxed = relaxed_muon_supercell(
        host_structure(label="Fe", lattice=3.7, species=("Fe",), positions=((0.0, 0.0, 0.0),)),
        (1, 1, 1),
        _SITE,
    )

    with pytest.raises(MuonDistortionError, match="matching pristine supercell"):
        map_muon_distortion(_IRON, relaxed, _SITE)


@pytest.mark.parametrize(
    ("species", "message"),
    [
        (("Fe",), "does not contain a muon marker"),
        (("H:mu", "mu"), "more than one muon marker"),
        (("H:mu",), "does not contain any host atoms"),
    ],
)
def test_muon_marker_is_validated(species, message) -> None:
    structure = host_structure(
        label="relaxed",
        lattice=3.0,
        species=species,
        positions=[(0.5, 0.0, 0.0), (0.25, 0.25, 0.25)][: len(species)],
        parent_structure_id=_IRON.id,
    )

    with pytest.raises(MuonDistortionError, match=message):
        map_muon_distortion(_IRON, structure, _SITE)


def test_pristine_host_needs_host_atoms() -> None:
    muon_only = host_structure(
        label="empty", lattice=3.0, species=("H:mu",), positions=((0.0, 0.0, 0.0),)
    )

    with pytest.raises(
        MuonDistortionError, match="Pristine structure does not contain any host atoms"
    ):
        map_muon_distortion(muon_only, relaxed_muon_supercell(_IRON, (1, 1, 1), _SITE), _SITE)


def test_errors_use_the_callers_exception_type() -> None:
    with pytest.raises(KeyError):
        map_muon_distortion(
            _IRON, relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE), (0.0, 0.0, 0.0), error=KeyError
        )


def test_equivalent_site_rotates_the_displacement_pattern() -> None:
    relaxed = relaxed_muon_supercell(_IRON, (3, 3, 3), _SITE, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)})
    distortion = map_muon_distortion(_IRON, relaxed, _SITE)

    image = equivalent_site_distortion(_IRON, distortion, (0.0, 0.5, 0.0))
    direct = map_muon_distortion(
        _IRON,
        relaxed_muon_supercell(
            _IRON, (3, 3, 3), (0.0, 0.5, 0.0), {(0.0, 1.0, 0.0): (0.0, 0.1, 0.0)}
        ),
        (0.0, 0.5, 0.0),
    )

    def _by_site(item):
        return sorted(
            (int(index), tuple(np.round(offset, 6)), tuple(np.round(vector, 6)))
            for index, offset, vector in zip(
                item.atom_indices, item.cell_offsets, item.distorted_vectors
            )
        )

    assert image.muon_fractional == pytest.approx((0.0, 0.5, 0.0))
    assert _by_site(image) == _by_site(direct)
    assert equivalent_site_distortion(_IRON, distortion, _SITE) is distortion


def test_equivalent_site_must_be_in_the_symmetry_orbit() -> None:
    distortion = map_muon_distortion(_IRON, relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE), _SITE)

    with pytest.raises(MuonDistortionError, match="not symmetry-equivalent"):
        equivalent_site_distortion(_IRON, distortion, (0.25, 0.0, 0.0))

    # Passing an explicit operation that does not map the source site onto the target raises.
    with pytest.raises(MuonDistortionError, match="does not map"):
        equivalent_site_distortion(
            _IRON,
            distortion,
            (0.25, 0.0, 0.0),
            operation=(np.eye(3), np.zeros(3)),
        )


def test_large_rigid_host_shift_exceeding_muon_tolerance_is_not_falsely_rejected() -> None:
    # A 1.58 A rigid translation of a 2x2x2 supercell exceeds DEFAULT_MUON_TOLERANCE_ANG (0.5 A),
    # yet the muon has not moved relative to the host lattice.
    relaxed = relaxed_muon_supercell(_IRON, (2, 2, 2), _SITE, {(1.0, 0.0, 0.0): (0.08, -0.04, 0.0)})
    drift_super = np.array([0.18, -0.15, 0.12])
    drift_cart_norm = float(np.linalg.norm(drift_super @ np.asarray(relaxed.lattice_vectors)))
    assert drift_cart_norm > 1.5

    drifted = Structure(
        label="largely-drifted",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row) + drift_super, 1.0)) for row in relaxed.fractional_positions
        ],
        parent_structure_id=_IRON.id,
    )

    baseline = map_muon_distortion(_IRON, relaxed, _SITE)
    distortion = map_muon_distortion(_IRON, drifted, _SITE)

    assert distortion.muon_offset_ang == pytest.approx(baseline.muon_offset_ang, abs=1e-9)
    np.testing.assert_allclose(distortion.displacements, baseline.displacements, atol=1e-9)
    assert host_frame_muon_fractional(_IRON, drifted) == pytest.approx(
        host_frame_muon_fractional(_IRON, relaxed), abs=1e-9
    )
    # Raw coordinates retain the drifted position while host-frame coordinates recover the site.
    assert distortion.raw_muon_fractional is not None
    assert distortion.host_frame_muon_fractional is not None
    raw_vs_host_delta = np.subtract(
        distortion.raw_muon_fractional, distortion.host_frame_muon_fractional
    )
    raw_vs_host_delta -= np.rint(raw_vs_host_delta)
    assert raw_vs_host_delta == pytest.approx(distortion.host_centroid_shift_fractional, abs=1e-9)


def test_multi_species_rigid_shift_and_host_only_centroid_shift() -> None:
    host = rutile_host()
    site = (0.5, 0.0, 0.0)
    relaxed = relaxed_muon_supercell(host, (2, 2, 2), site)
    # Shift by (0.31, -0.27, 0.35) in host unit cell (> 2.0 A, exceeding inter-sublattice spacing!).
    drift_unit = np.array([0.31, -0.27, 0.35])
    drift_super = drift_unit / 2.0
    drifted = Structure(
        label="drifted-rutile",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row) + drift_super, 1.0)) for row in relaxed.fractional_positions
        ],
        parent_structure_id=host.id,
    )

    shift = host_centroid_shift_fractional(host, drifted)
    assert shift == pytest.approx(tuple(drift_unit), abs=1e-12)
    assert host_frame_muon_fractional(host, drifted) == pytest.approx(site, abs=1e-12)

    distortion = map_muon_distortion(host, drifted, site)
    assert distortion.muon_offset_ang == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(distortion.displacements, 0.0, atol=1e-9)

    # host_centroid_shift_fractional also works on a host-only structure without a muon marker.
    host_only = Structure(
        label="host-only-rutile",
        lattice_vectors=drifted.lattice_vectors,
        species=list(drifted.species[:-1]),
        fractional_positions=[list(row) for row in drifted.fractional_positions[:-1]],
        parent_structure_id=host.id,
    )
    assert host_centroid_shift_fractional(host, host_only) == pytest.approx(
        tuple(drift_unit), abs=1e-12
    )


def test_oblique_triclinic_p_bar_1_pairs_accurately_under_rigid_shift_and_equivalent_site() -> None:
    # Strongly sheared triclinic P-1 cell where naive component-wise fractional rounding fails.
    triclinic = host_structure(
        label="Triclinic P-1",
        lattice=[[4.0, 0.0, 0.0], [-3.6, 2.0, 0.0], [1.2, 0.5, 3.8]],
        species=("Si", "O", "O"),
        positions=((0.0, 0.0, 0.0), (0.21, 0.34, 0.17), (0.79, 0.66, 0.83)),
    )
    site_a = (0.15, 0.25, 0.35)
    site_b = (0.85, 0.75, 0.65)  # inversion image of site_a under P-1
    displacement = (0.09, -0.05, 0.04)
    relaxed = relaxed_muon_supercell(triclinic, (2, 2, 2), site_a, {(0.0, 0.0, 0.0): displacement})
    drift_super = np.array([0.14, -0.11, 0.09])
    drifted = Structure(
        label="drifted-triclinic",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row) + drift_super, 1.0)) for row in relaxed.fractional_positions
        ],
        parent_structure_id=triclinic.id,
    )

    distortion = map_muon_distortion(triclinic, drifted, site_a)
    moved = np.flatnonzero(np.linalg.norm(distortion.displacements, axis=1) > 1e-6)
    assert moved.size == 1
    assert distortion.displacements[int(moved[0])] == pytest.approx(displacement, abs=1e-9)

    # Carry distortion to the inversion-equivalent site in the sheared triclinic cell.
    inverted = equivalent_site_distortion(triclinic, distortion, site_b)
    assert inverted.muon_fractional == pytest.approx(site_b, abs=1e-9)
    inv_moved = np.flatnonzero(np.linalg.norm(inverted.displacements, axis=1) > 1e-6)
    assert inv_moved.size == 1
    assert inverted.displacements[int(inv_moved[0])] == pytest.approx(
        tuple(-v for v in displacement), abs=1e-9
    )


@pytest.mark.parametrize("drift_ang", [0.2, 0.6], ids=["small-0.2A-drift", "large-0.6A-drift"])
def test_saved_raw_drifted_site_is_accepted_and_aligned_into_pristine_host_frame(
    drift_ang: float,
) -> None:
    # Existing saved sites from MuonRelaxationController store the raw folded coordinate
    # (muon_final_fractional_position_host) of the relaxed cell. Under both a small (0.2 A)
    # and a >0.5 A (0.6 A) rigid cell drift, passing that raw saved site must never fail the
    # 0.5 A check and must align cleanly into the pristine host frame.
    # Part 1: symmetric radial displacement around _SITE (zero net host centroid bias).
    relaxed = relaxed_muon_supercell(
        _IRON,
        (3, 3, 3),
        _SITE,
        {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0), (0.0, 0.0, 0.0): (-0.1, 0.0, 0.0)},
    )
    drift_unit = np.array([drift_ang / 3.0, -0.25 * drift_ang / 3.0, 0.15 * drift_ang / 3.0])
    drift_super = drift_unit / 3.0
    drifted = Structure(
        label=f"drifted-{drift_ang}",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row) + drift_super, 1.0)) for row in relaxed.fractional_positions
        ],
        parent_structure_id=_IRON.id,
    )
    saved_raw_site = tuple(float(v) for v in np.mod(np.asarray(_SITE) + drift_unit, 1.0))

    baseline = map_muon_distortion(_IRON, relaxed, _SITE)
    distortion = map_muon_distortion(_IRON, drifted, saved_raw_site)

    assert distortion.muon_fractional == pytest.approx(_SITE, abs=1e-12)
    assert distortion.muon_offset_ang == pytest.approx(baseline.muon_offset_ang, abs=1e-9)
    assert distortion.raw_muon_fractional == pytest.approx(saved_raw_site, abs=1e-12)
    inv_super = np.linalg.inv(distortion.supercell_lattice)
    pristine_diff_super = (distortion.pristine_vectors - baseline.pristine_vectors) @ inv_super
    np.testing.assert_allclose(pristine_diff_super, np.rint(pristine_diff_super), atol=1e-9)
    np.testing.assert_allclose(distortion.displacements, baseline.displacements, atol=1e-9)
    moved = np.flatnonzero(np.linalg.norm(distortion.displacements, axis=1) > 1e-9)
    assert moved.size == 2

    # Symmetry-equivalent expansion using either the pristine image or the drifted raw image
    # (with or without explicit operation) carries the distortion cleanly.
    rot_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    raw_equiv = tuple(float(v) for v in np.mod(np.asarray(saved_raw_site) @ rot_90.T, 1.0))
    carried_op = equivalent_site_distortion(
        _IRON, distortion, raw_equiv, operation=(rot_90, np.zeros(3))
    )
    carried_auto = equivalent_site_distortion(_IRON, distortion, raw_equiv)
    expected_equiv = equivalent_site_distortion(_IRON, baseline, (0.0, 0.5, 0.0))

    assert carried_op.muon_fractional == pytest.approx((0.0, 0.5, 0.0), abs=1e-9)
    assert carried_auto.muon_fractional == pytest.approx((0.0, 0.5, 0.0), abs=1e-9)
    np.testing.assert_allclose(carried_op.displacements, expected_equiv.displacements, atol=1e-9)
    np.testing.assert_allclose(carried_auto.displacements, expected_equiv.displacements, atol=1e-9)

    # Part 2: asymmetric single-atom displacement + drift uses one canonical centroid-shift frame
    # conversion so raw-frame input matches host_frame_muon_fractional bit-for-bit.
    asym_relaxed = relaxed_muon_supercell(
        _IRON, (3, 3, 3), _SITE, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
    )
    asym_drifted = Structure(
        label=f"asym-drifted-{drift_ang}",
        lattice_vectors=asym_relaxed.lattice_vectors,
        species=list(asym_relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row) + drift_super, 1.0))
            for row in asym_relaxed.fractional_positions
        ],
        parent_structure_id=_IRON.id,
    )
    via_raw = map_muon_distortion(_IRON, asym_drifted, saved_raw_site, coordinate_frame="raw")
    via_auto = map_muon_distortion(_IRON, asym_drifted, saved_raw_site, coordinate_frame="auto")
    host_muon = host_frame_muon_fractional(_IRON, asym_drifted)
    via_host = map_muon_distortion(_IRON, asym_drifted, host_muon, coordinate_frame="host")
    assert via_raw.muon_fractional == pytest.approx(via_host.muon_fractional, abs=1e-12)
    assert via_auto.muon_fractional == pytest.approx(via_host.muon_fractional, abs=1e-12)
    assert via_raw.muon_offset_ang == pytest.approx(via_host.muon_offset_ang, abs=1e-12)
    np.testing.assert_allclose(via_raw.pristine_vectors, via_host.pristine_vectors, atol=1e-12)
    np.testing.assert_allclose(via_raw.distorted_vectors, via_host.distorted_vectors, atol=1e-12)
    np.testing.assert_allclose(via_raw.displacements, via_host.displacements, atol=1e-12)


def test_one_atom_cell_rigid_shift_treats_raw_and_host_frames_identically() -> None:
    # A 1-atom 3 A Fe cell rigidly translated by 0.15 A (0.05 fractional along x) has zero
    # internal distortion: passing the raw drifted site (0.55, 0, 0) or the pristine host site
    # (0.50, 0, 0) under "auto", "raw", or "host" must give the exact same zero-displacement map.
    shifted_one_atom = Structure(
        label="one-atom-shifted",
        lattice_vectors=_IRON.lattice_vectors,
        species=["Fe", "H:mu"],
        fractional_positions=[[0.05, 0.0, 0.0], [0.55, 0.0, 0.0]],
        parent_structure_id=_IRON.id,
    )
    from_host = map_muon_distortion(
        _IRON, shifted_one_atom, (0.50, 0.0, 0.0), coordinate_frame="host"
    )
    from_host_auto = map_muon_distortion(
        _IRON, shifted_one_atom, (0.50, 0.0, 0.0), coordinate_frame="auto"
    )
    from_raw = map_muon_distortion(
        _IRON, shifted_one_atom, (0.55, 0.0, 0.0), coordinate_frame="raw"
    )
    from_raw_auto = map_muon_distortion(
        _IRON, shifted_one_atom, (0.55, 0.0, 0.0), coordinate_frame="auto"
    )

    for mapped in (from_host, from_host_auto, from_raw, from_raw_auto):
        assert mapped.muon_fractional == pytest.approx((0.50, 0.0, 0.0), abs=1e-12)
        assert mapped.raw_muon_fractional == pytest.approx((0.55, 0.0, 0.0), abs=1e-12)
        assert mapped.host_centroid_shift_fractional == pytest.approx((0.05, 0.0, 0.0), abs=1e-12)
        assert mapped.muon_offset_ang == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(mapped.displacements, 0.0, atol=1e-12)

    with pytest.raises(MuonDistortionError, match="coordinate_frame"):
        map_muon_distortion(
            _IRON,
            shifted_one_atom,
            (0.50, 0.0, 0.0),
            coordinate_frame="invalid",  # type: ignore[arg-type]
        )


def test_auto_frame_removes_sub_rms_rigid_drift_when_local_ligand_relaxation_is_large() -> None:
    # CoF2 2x2x2 with large near-muon ligand relaxations (centered RMS ~0.114 A) rigidly
    # translated by (0.07, 0.03, 0.02) A (0.0787 A < 0.114 A): passing the saved raw folded
    # muon site under default coordinate_frame="auto" must still detect bulk drift via the
    # median displacement test and avoid injecting a 0.0787 A shift onto every bulk host ion.
    host = cof2_host()
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    site_4c = (0.0, 0.5, 0.0)
    muon_cart = np.asarray(site_4c, dtype=float) @ lattice
    fx = float(host.fractional_positions[2][0])

    def _radial(pos: tuple[float, float, float], change: float) -> tuple[float, float, float]:
        vec = np.asarray(pos, dtype=float) @ lattice - muon_cart
        delta = change * vec / np.linalg.norm(vec)
        return (float(delta[0]), float(delta[1]), float(delta[2]))

    moves = {
        (fx, fx, 0.0): _radial((fx, fx, 0.0), -0.50),
        (-fx, 1.0 - fx, 0.0): _radial((-fx, 1.0 - fx, 0.0), -0.57),
        (0.0, 0.0, 0.0): _radial((0.0, 0.0, 0.0), 0.14),
        (0.0, 1.0, 0.0): _radial((0.0, 1.0, 0.0), 0.17),
    }
    relaxed = relaxed_muon_supercell(host, (2, 2, 2), site_4c, moves)
    drift_cart = np.array([0.07, 0.03, 0.02], dtype=float)
    drift_unit = drift_cart @ np.linalg.inv(lattice)
    drift_super = drift_unit / 2.0
    drifted = Structure(
        label="cof2-sub-rms-drifted",
        lattice_vectors=relaxed.lattice_vectors,
        species=list(relaxed.species),
        fractional_positions=[
            list(np.mod(np.asarray(row, dtype=float) + drift_super, 1.0))
            for row in relaxed.fractional_positions
        ],
        parent_structure_id=host.id,
    )
    saved_raw_site = tuple(float(v) for v in np.mod(np.asarray(site_4c) + drift_unit, 1.0))

    mapped = map_muon_distortion(host, drifted, saved_raw_site)
    # Bulk ions retain near-zero displacement (median << 0.0787 A) and muon aligns to 4c.
    assert np.median(np.linalg.norm(mapped.displacements, axis=1)) < 0.005
    assert nearest_image_distance(mapped.muon_fractional, site_4c, lattice) < 0.015


def test_analyze_host_frame_muon_geometry_pairs_once_and_matches_components(monkeypatch) -> None:
    import mufinder.science.muon_distortion as md

    host = Structure(
        label="cubic_si",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    # 2x1x1 supercell with rigid drift (+0.10 host frac along a = +0.40 Å) and
    # balanced host relaxation (+-0.015 along c = +-0.06 Å).
    relaxed = Structure(
        label="relaxed_2x1x1",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[
            [0.05, 0.0, 0.015],
            [0.55, 0.0, 0.985],
            [0.30, 0.2875, 0.25],
        ],
    )

    pair_calls = 0
    real_pair = md._pair_host_only

    def _counting_pair(*args, **kwargs):
        nonlocal pair_calls
        pair_calls += 1
        return real_pair(*args, **kwargs)

    monkeypatch.setattr(md, "_pair_host_only", _counting_pair)

    geom = md.analyze_host_frame_muon_geometry(host, relaxed)
    assert pair_calls == 1
    assert geom.supercell_matrix == ((2, 0, 0), (0, 1, 0), (0, 0, 1))
    assert geom.host_centroid_shift_fractional == pytest.approx((0.10, 0.0, 0.0), abs=1e-6)
    assert geom.host_centroid_shift_ang == pytest.approx(0.40, abs=1e-5)
    assert geom.host_frame_muon_fractional == pytest.approx((0.5, 0.2875, 0.25), abs=1e-6)
    assert geom.max_host_displacement_ang == pytest.approx(0.06, abs=1e-5)

    # Results match individual helpers and map_muon_distortion.
    mapped = md.map_muon_distortion(
        host, relaxed, geom.host_frame_muon_fractional, coordinate_frame="host"
    )
    assert geom.max_host_displacement_ang == pytest.approx(
        float(np.max(np.linalg.norm(mapped.displacements, axis=1))), abs=1e-8
    )


def test_supercell_host_centroid_shift_handles_rigid_drift_exceeding_half_host_cell() -> None:
    import mufinder.science.muon_distortion as md

    # 2x1x1 supercell (a_host = 4.0 Å, a_super = 8.0 Å). Rigid drift of +0.30 supercell frac
    # equals +0.60 a_host (> 0.5 a_host!), which aliases in primitive-host fractional coordinates.
    seed = Structure(
        label="seed_2x1x1",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Co", "F", "Co", "F", "H:mu"],
        fractional_positions=[
            [0.00, 0.0, 0.0],
            [0.15, 0.3, 0.0],
            [0.50, 0.0, 0.0],
            [0.65, 0.3, 0.0],
            [0.25, 0.5, 0.5],
        ],
    )
    # Species-grouped -out.cell shifted by +0.30 supercell frac + balanced +-0.01 along c.
    relaxed = Structure(
        label="out_2x1x1",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Co", "Co", "F", "F", "H:mu"],
        fractional_positions=[
            [0.30, 0.0, 0.01],
            [0.80, 0.0, 0.99],
            [0.45, 0.3, 0.01],
            [0.95, 0.3, 0.99],
            [0.55, 0.5, 0.5],
        ],
    )

    shift_super = md.supercell_host_centroid_shift_fractional(seed, relaxed)
    assert shift_super == pytest.approx((0.30, 0.0, 0.0), abs=1e-8)
    corrected_muon = np.asarray(relaxed.fractional_positions[-1]) - np.asarray(shift_super)
    assert nearest_image_distance(
        seed.fractional_positions[-1], corrected_muon, relaxed.lattice_vectors
    ) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    "translation_ang", ((0.003, 0.0, 0.0), (0.05, -0.02, 0.01), (0.3, 0.2, -0.1))
)
def test_the_median_drift_follows_a_rigid_translation_and_ignores_the_pushed_ions(
    translation_ang,
) -> None:
    # The muon pushes its two nearest ions; the rest of the 27-ion host stays put.
    relaxed = relaxed_muon_supercell(
        _IRON,
        (3, 3, 3),
        _SITE,
        {(0.0, 0.0, 0.0): (-0.15, 0.0, 0.0), (1.0, 0.0, 0.0): (0.15, 0.05, 0.0)},
    )
    translated = rigidly_drifted(relaxed, translation_ang)
    expected = np.asarray(translation_ang) @ np.linalg.inv(np.asarray(relaxed.lattice_vectors))

    still = rigid_host_drift_median_supercell_fractional(_IRON, relaxed)
    moved = rigid_host_drift_median_supercell_fractional(_IRON, translated)

    np.testing.assert_allclose(still, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.subtract(moved, still), expected, atol=1e-12)
    # The gated centroid used by the distortion readouts is a different measure.
    assert rigid_host_drift_supercell_fractional(_IRON, relaxed) == pytest.approx((0.0, 0.0, 0.0))


def test_the_median_drift_turns_with_the_cell() -> None:
    # Every ion moved, so no estimate can lean on ions left at their pristine sites.
    host, cell = hexagonal_cell_relaxed_everywhere()
    turned = host_operation_image(cell, HEXAGONAL_REPEATS, HEXAGONAL_THREEFOLD, (0.0, 0.0, 0.0))
    counts = np.diag(np.asarray(HEXAGONAL_REPEATS, dtype=float))
    rotation = np.linalg.inv(counts) @ HEXAGONAL_THREEFOLD @ counts

    drift = np.asarray(rigid_host_drift_median_supercell_fractional(host, cell))
    turned_drift = np.asarray(rigid_host_drift_median_supercell_fractional(host, turned))

    lattice = np.asarray(cell.lattice_vectors, dtype=float)
    assert np.linalg.norm(drift @ lattice) > 1e-5
    np.testing.assert_allclose(turned_drift @ lattice, (rotation @ drift) @ lattice, atol=1e-9)


def test_the_geometric_median_of_a_bare_majority_is_where_that_majority_sits() -> None:
    rows = np.vstack([np.zeros((501, 3)), np.tile([0.1, 0.0, 0.0], (500, 1))])

    np.testing.assert_array_equal(geometric_median(rows), [0.0, 0.0, 0.0])
    # Two rows have every point between them as a median; the mean is the one given.
    np.testing.assert_allclose(
        geometric_median(np.array([[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]])), 0.0, atol=1e-15
    )


@pytest.mark.parametrize("noise_ang", (1e-5, 1e-4, 1e-3))
def test_the_geometric_median_of_two_equal_clusters_is_their_minimiser(noise_ang) -> None:
    # Twenty rows at 0 and twenty at 0.1 Å: the summed distance is nearly flat
    # between them, and the median is still its one minimiser.
    rng = np.random.default_rng(11)
    for _trial in range(10):
        rows = np.vstack([np.zeros((20, 3)), np.tile([0.1, 0.0, 0.0], (20, 1))])
        rows += rng.normal(0.0, noise_ang, rows.shape)

        median = geometric_median(rows)

        def total(point, rows=rows):
            return float(np.linalg.norm(rows - point, axis=1).sum())

        # No step along any axis lowers the summed distance.
        for axis in np.eye(3):
            for step in (1e-6, -1e-6):
                assert total(median + step * axis) >= total(median) - 1e-12


def test_the_geometric_median_of_no_rows_raises_the_given_error() -> None:
    with pytest.raises(MuonDistortionError, match="no host ion displacements"):
        geometric_median(np.empty((0, 3)))
    with pytest.raises(ValueError, match="no host ion displacements"):
        geometric_median(np.empty((0, 3)), error=ValueError)
