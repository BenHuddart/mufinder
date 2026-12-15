"""Golden-value tests pinning Wyckoff assignments for representative hosts.

The expected values were recorded from the original (unoptimised) implementation
of :func:`assign_cluster_wyckoff_sites`, so any performance work on the module has
to reproduce them exactly: labels, positions, multiplicities, site symmetries,
special flags, and match distances.
"""

from __future__ import annotations

from itertools import combinations, permutations, product
from uuid import UUID

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science import spglib_compat, wyckoff_analysis
from mufinder.science.lattice import (
    fractional_to_cartesian,
    minimum_image_distance,
    nearest_image_distance,
    nearest_image_distance_matrix,
)
from mufinder.science.relaxation_analysis import (
    RelaxedMuonSite,
    RelaxationClusterSummary,
    _wrap_fractional,
    cluster_connected_components,
)
from mufinder.science.site_generation import lattice_frac_to_cart
from mufinder.science.spglib_compat import (
    get_crystal_symmetry,
    spglib_cell,
    symmetry_operations,
    symmetry_orbit,
)
from mufinder.science.wyckoff_analysis import (
    SymmetryLocus,
    _deduplicate_positions,
    _project_nearby_special_candidates,
    _project_to_constraints,
    _screen_operation_pairs,
    assign_cluster_wyckoff_sites,
    filter_spin_preserving_operations,
    project_to_symmetry_locus,
    symmetrize_structure_to_operations,
    wyckoff_label_for_position,
)
from tests.support.symmetry_hosts import (
    bcc_host as _bcc_host,
    cof2_host as _cof2_host,
    fcc_primitive_host as _fcc_primitive_host,
    gdru2si2_host as _gdru2si2_host,
    hcp_host as _hcp_host,
    rutile_host as _rutile_host,
    triclinic_host as _triclinic_host,
)


_HOSTS = {
    "bcc": (
        _bcc_host,
        [
            (0.10, 0.10, 0.10),
            (0.12, 0.10, 0.10),
            (0.30, 0.30, 0.30),
            (0.32, 0.30, 0.31),
            (0.60, 0.20, 0.40),
            (0.61, 0.21, 0.40),
            (0.80, 0.80, 0.10),
            (0.25, 0.75, 0.50),
            (0.49, 0.01, 0.00),
            (0.51, 0.00, 0.02),
            (0.24, 0.01, 0.00),
        ],
        0.3,
    ),
    "triclinic": (
        _triclinic_host,
        [(0.10, 0.10, 0.10), (0.112, 0.104, 0.100), (0.5, 0.5, 0.5), (0.8, 0.8, 0.8)],
        0.2,
    ),
    "hcp": (
        _hcp_host,
        [
            (0.01, 0.00, 0.01),
            (0.0, 0.0, 0.5),
            (1.0 / 3.0, 2.0 / 3.0, 0.62),
            (0.34, 0.66, 0.63),
            (0.5, 0.0, 0.0),
            (0.2, 0.1, 0.3),
        ],
        0.3,
    ),
    "rutile": (
        _rutile_host,
        [(0.5, 0.0, 0.0), (0.5, 0.01, 0.49), (0.0, 0.5, 0.25), (0.3, 0.0, 0.5), (0.12, 0.27, 0.41)],
        0.3,
    ),
    "fcc": (
        _fcc_primitive_host,
        [(0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.26, 0.25, 0.24), (0.1, 0.3, 0.2)],
        0.3,
    ),
}


def _site(host: Structure, index: int, fractional: tuple[float, float, float]) -> RelaxedMuonSite:
    return RelaxedMuonSite(
        job_id=UUID(int=index + 1),
        job_label=f"site-{index}",
        charge_state="positive_muon",
        structure_id=UUID(int=1000 + index),
        site_id=None,
        folded_fractional_position=fractional,
        cartesian_position_ang=tuple(lattice_frac_to_cart(fractional, host.lattice_vectors)),
        total_energy_ev=-10.0 + 0.05 * index,
    )


def _singleton(sites: list[RelaxedMuonSite], index: int) -> RelaxationClusterSummary:
    site = sites[index]
    return RelaxationClusterSummary(
        cluster_index=index + 1,
        size=1,
        representative_index=index,
        representative_job_id=site.job_id,
        representative_fractional_position=site.folded_fractional_position,
        representative_cartesian_position_ang=site.cartesian_position_ang,
        minimum_relative_energy_ev=0.0,
        average_relative_energy_ev=0.0,
        standard_deviation_ev=0.0,
        member_indexes=(index,),
    )


def _case(host_name: str, grouping: str):
    factory, fractions, tolerance = _HOSTS[host_name]
    host = factory()
    sites = [_site(host, index, fraction) for index, fraction in enumerate(fractions)]
    if grouping == "connected":
        clusters = cluster_connected_components(sites, host, tolerance_ang=tolerance).clusters
    else:
        clusters = [_singleton(sites, index) for index in range(len(sites))]
    return host, sites, clusters


# (cluster index, label, position, site symmetry, special, max distance Å, mean distance Å)
_EXPECTED = {
    ("bcc", "connected"): [
        (
            1,
            "16f",
            (0.10333333333333333, 0.10333333333333333, 0.10333333333333333),
            ".3m",
            True,
            0.08660254037844384,
            0.05773502691896254,
        ),
        (2, "16f", (0.305, 0.305, 0.305), ".3m", True, 0.08291561975888508, 0.06310844497405352),
        (3, "48k", (0.6025, 0.205, 0.3975), "..m", True, 0.04677071733467394, 0.038694669559731845),
        (4, "48k", (0.8, 0.8, 0.1), "..m", True, 0.0, 0.0),
        (5, "24h", (0.25, 0.75, 0.5), "m.m2", True, 0.0, 0.0),
        (6, "6b", (0.5, 0.0, 0.0), "4/mm.m", True, 0.11180339887498951, 0.09125703849682215),
        (7, "12e", (0.24, 0.0, 0.0), "4m.m", True, 0.05, 0.05),
    ],
    ("bcc", "singles"): [
        (1, "16f", (0.1, 0.1, 0.1), ".3m", True, 0.0, 0.0),
        (
            2,
            "16f",
            (0.10666666666666666, 0.10666666666666667, 0.10666666666666667),
            ".3m",
            True,
            0.08164965809277262,
            0.08164965809277262,
        ),
        (3, "16f", (0.3, 0.3, 0.3), ".3m", True, 0.0, 0.0),
        (4, "16f", (0.31, 0.31, 0.31), ".3m", True, 0.07071067811865482, 0.07071067811865482),
        (5, "48k", (0.6, 0.2, 0.4), "..m", True, 0.0, 0.0),
        (6, "48k", (0.605, 0.21, 0.395), "..m", True, 0.03535533905932741, 0.03535533905932741),
        (7, "48k", (0.8, 0.8, 0.1), "..m", True, 0.0, 0.0),
        (8, "24h", (0.25, 0.75, 0.5), "m.m2", True, 0.0, 0.0),
        (9, "6b", (0.5, 0.0, 0.0), "4/mm.m", True, 0.07071067811865478, 0.07071067811865478),
        (10, "6b", (0.5, 0.0, 0.0), "4/mm.m", True, 0.11180339887498951, 0.11180339887498951),
        (11, "12e", (0.24, 0.0, 0.0), "4m.m", True, 0.05, 0.05),
    ],
    ("triclinic", "connected"): [
        (1, "1a", (0.106, 0.102, 0.1), "1", False, 0.0628334305923209, 0.0628334305923208),
        (2, "1a", (0.5, 0.5, 0.5), "1", False, 0.0, 0.0),
        (3, "1a", (0.8, 0.8, 0.8), "1", False, 0.0, 0.0),
    ],
    ("triclinic", "singles"): [
        (1, "1a", (0.1, 0.1, 0.1), "1", False, 0.0, 0.0),
        (2, "1a", (0.112, 0.104, 0.1), "1", False, 0.0, 0.0),
        (3, "1a", (0.5, 0.5, 0.5), "1", False, 0.0, 0.0),
        (4, "1a", (0.8, 0.8, 0.8), "1", False, 0.0, 0.0),
    ],
    ("hcp", "connected"): [
        (1, "2a", (0.0, 0.0, 0.0), "-3m.", True, 0.06119493443088243, 0.030597467215441307),
        (
            2,
            "4f",
            (1.0 / 3.0, 2.0 / 3.0, 0.625),
            "3m.",
            True,
            0.04530433202244567,
            0.03567716601122285,
        ),
        (3, "6g", (0.5, 0.0, 0.0), ".2/m.", True, 0.0, 0.0),
        (4, "12k", (0.2, 0.1, 0.3), ".m.", True, 0.0, 0.0),
    ],
    ("hcp", "singles"): [
        (1, "2a", (0.0, 0.0, 0.0), "-3m.", True, 0.06119493443088243, 0.06119493443088243),
        (2, "2a", (0.0, 0.0, 0.5), "-3m.", True, 0.0, 0.0),
        (3, "4f", (1.0 / 3.0, 2.0 / 3.0, 0.62), "3m.", True, 0.0, 0.0),
        (
            4,
            "4f",
            (1.0 / 3.0, 2.0 / 3.0, 0.63),
            "3m.",
            True,
            0.03706588728197406,
            0.03706588728197406,
        ),
        (5, "6g", (0.5, 0.0, 0.0), ".2/m.", True, 0.0, 0.0),
        (6, "12k", (0.2, 0.1, 0.3), ".m.", True, 0.0, 0.0),
    ],
    ("rutile", "connected"): [
        (1, "4c", (0.5, 0.0, 0.0), "2/m..", True, 0.05464477742657577, 0.027322388713287887),
        (2, "4d", (0.0, 0.5, 0.25), "-4..", True, 0.0, 0.0),
        (3, "8i", (0.3, 0.0, 0.5), "m..", True, 0.0, 0.0),
        (4, "16k", (0.12, 0.27, 0.41), "1", False, 0.0, 0.0),
    ],
    ("rutile", "singles"): [
        (1, "4c", (0.5, 0.0, 0.0), "2/m..", True, 0.0, 0.0),
        (2, "4c", (0.5, 0.0, 0.5), "2/m..", True, 0.05464477742657574, 0.05464477742657574),
        (3, "4d", (0.0, 0.5, 0.25), "-4..", True, 0.0, 0.0),
        (4, "8i", (0.3, 0.0, 0.5), "m..", True, 0.0, 0.0),
        (5, "16k", (0.12, 0.27, 0.41), "1", False, 0.0, 0.0),
    ],
    ("fcc", "connected"): [
        (1, "4b", (0.5, 0.5, 0.5), "m-3m", True, 0.0, 0.0),
        (2, "8c", (0.25, 0.25, 0.25), "-43m", True, 0.025526554800834385, 0.012763277400417192),
        (
            3,
            "48g",
            (1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0),
            "2.mm",
            True,
            0.19026370588679758,
            0.19026370588679758,
        ),
    ],
    ("fcc", "singles"): [
        (1, "4b", (0.5, 0.5, 0.5), "m-3m", True, 0.0, 0.0),
        (2, "8c", (0.25, 0.25, 0.25), "-43m", True, 0.0, 0.0),
        (3, "8c", (0.25, 0.25, 0.25), "-43m", True, 0.025526554800834385, 0.025526554800834385),
        (
            4,
            "48g",
            (1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0),
            "2.mm",
            True,
            0.19026370588679758,
            0.19026370588679758,
        ),
    ],
}

_SPACE_GROUPS = {
    "bcc": (229, "Im-3m"),
    "triclinic": (1, "P1"),
    "hcp": (194, "P6_3/mmc"),
    "rutile": (136, "P4_2/mnm"),
    "fcc": (225, "Fm-3m"),
}


@pytest.mark.parametrize(("host_name", "grouping"), sorted(_EXPECTED), ids=lambda value: str(value))
def test_wyckoff_assignments_match_recorded_golden_values(host_name: str, grouping: str) -> None:
    host, sites, clusters = _case(host_name, grouping)

    assignments = assign_cluster_wyckoff_sites(sites, clusters, host, match_tolerance_ang=0.25)

    expected = _EXPECTED[(host_name, grouping)]
    assert [assignment.cluster_index for assignment in assignments] == [row[0] for row in expected]
    for assignment, (_, label, position, site_symbol, special, max_distance, mean_distance) in zip(
        assignments, expected, strict=True
    ):
        match = assignment.match
        assert match.matched is True
        assert match.label == label
        assert match.letter == label.lstrip("0123456789")
        assert match.multiplicity == int(label.rstrip("abcdefghijklmnopqrstuvwxyz"))
        assert match.fractional_position == pytest.approx(position, abs=1e-12)
        assert match.cartesian_position_ang == pytest.approx(
            lattice_frac_to_cart(position, host.lattice_vectors), abs=1e-9
        )
        assert match.site_symmetry_symbol == site_symbol
        assert (match.space_group_number, match.space_group_symbol) == _SPACE_GROUPS[host_name]
        assert match.special is special
        assert match.occupied is False
        assert match.max_distance_ang == pytest.approx(max_distance, abs=1e-12)
        assert match.mean_distance_ang == pytest.approx(mean_distance, abs=1e-12)
        assert match.warnings == ()


def test_wyckoff_assignment_reports_cluster_with_no_consistent_site_as_unmatched() -> None:
    host, sites, _ = _case("bcc", "singles")
    # A 6b-like pair plus a 16f-like outlier: no single orbit is within 0.05 Å of all three.
    merged = RelaxationClusterSummary(
        cluster_index=1,
        size=3,
        representative_index=8,
        representative_job_id=sites[8].job_id,
        representative_fractional_position=sites[8].folded_fractional_position,
        representative_cartesian_position_ang=sites[8].cartesian_position_ang,
        minimum_relative_energy_ev=0.0,
        average_relative_energy_ev=0.0,
        standard_deviation_ev=0.0,
        member_indexes=(0, 8, 9),
    )

    assignments = assign_cluster_wyckoff_sites(sites, [merged], host, match_tolerance_ang=0.05)

    assert assignments[0].match.matched is False
    assert assignments[0].match.label == ""
    assert "No unoccupied Wyckoff position" in assignments[0].match.warnings[0]


def test_repeated_wyckoff_assignment_returns_identical_results() -> None:
    host, sites, clusters = _case("bcc", "connected")

    first = assign_cluster_wyckoff_sites(sites, clusters, host, match_tolerance_ang=0.25)
    second = assign_cluster_wyckoff_sites(sites, clusters, host, match_tolerance_ang=0.25)
    tighter = assign_cluster_wyckoff_sites(sites, clusters, host, match_tolerance_ang=0.04)

    assert second == first
    # The tolerance participates in the result, so a different tolerance must not reuse it.
    assert [assignment.match.matched for assignment in tighter] != [
        assignment.match.matched for assignment in first
    ]


def _host_operations(host: Structure) -> tuple[list[np.ndarray], list[np.ndarray]]:
    symmetry = get_crystal_symmetry(spglib_cell(host), symprec=1e-5)
    assert symmetry is not None
    rotations = [np.asarray(rotation, dtype=float) for rotation in symmetry["rotations"]]
    translations = [
        np.asarray(translation, dtype=float) for translation in symmetry["translations"]
    ]
    return rotations, translations


def _brute_force_special_candidates(reference, rotations, translations, lattice, *, tolerance_ang):
    """Project onto every non-identity operation and every pair of them, as originally implemented."""

    identity = np.eye(3)
    operations = [
        (rotation, translation)
        for rotation, translation in zip(rotations, translations, strict=True)
        if not (
            np.allclose(rotation, identity)
            and np.allclose(translation - np.round(translation), 0.0)
        )
    ]
    candidates = [_project_to_constraints(reference, (operation,)) for operation in operations]
    candidates += [_project_to_constraints(reference, pair) for pair in combinations(operations, 2)]
    cutoff = max(tolerance_ang * 2.0, tolerance_ang + 0.1)
    nearby = [
        candidate
        for candidate in candidates
        if candidate is not None and minimum_image_distance(candidate, reference, lattice) <= cutoff
    ]
    return _deduplicate_positions(nearby, lattice, tolerance_ang=1e-4)


@pytest.mark.parametrize(
    ("host_factory", "reference"),
    [
        (_bcc_host, (0.51, 0.005, 0.01)),
        (_bcc_host, (0.103, 0.101, 0.099)),
        (_hcp_host, (0.34, 0.66, 0.63)),
        (_rutile_host, (0.49, 0.01, 0.02)),
        (_rutile_host, (0.12, 0.27, 0.41)),
        (_fcc_primitive_host, (0.26, 0.25, 0.24)),
    ],
)
def test_special_candidates_match_brute_force_projection_over_all_operation_pairs(
    host_factory, reference
) -> None:
    host = host_factory()
    rotations, translations = _host_operations(host)

    expected = _brute_force_special_candidates(
        reference, rotations, translations, host.lattice_vectors, tolerance_ang=0.25
    )
    actual = _project_nearby_special_candidates(
        reference, rotations, translations, host.lattice_vectors, tolerance_ang=0.25
    )

    assert len(expected) > 1
    assert actual == expected


@pytest.mark.parametrize("host_factory", [_bcc_host, _hcp_host, _rutile_host, _fcc_primitive_host])
def test_symmetry_orbit_matches_greedy_pairwise_deduplication(host_factory) -> None:
    host = host_factory()
    rotations, translations = _host_operations(host)
    lattice = host.lattice_vectors

    for point in ((0.5, 0.0, 0.0), (0.25, 0.25, 0.25), (0.12, 0.27, 0.41), (0.0, 0.0, 0.999999999)):
        images = [
            np.dot(rotation, np.asarray(point)) + translation
            for rotation, translation in zip(rotations, translations, strict=True)
        ]
        expected: list[tuple[float, float, float]] = []
        for image in images:
            # Wrapped twice, as originally: ``-1e-17 % 1.0`` is ``1.0``, and the second wrap folds it to 0.
            wrapped = _wrap_fractional(_wrap_fractional(image))
            if not any(
                minimum_image_distance(wrapped, existing, lattice) <= 1e-5 for existing in expected
            ):
                expected.append(wrapped)

        orbit = symmetry_orbit(
            point, (rotations, translations), lattice_vectors=lattice, tolerance=1e-5
        )

        assert len(orbit) == len(expected)
        for actual_position, expected_position in zip(orbit, expected, strict=True):
            assert actual_position == pytest.approx(expected_position, abs=1e-12)


@pytest.fixture
def fresh_wyckoff_caches():
    """Keep results computed with monkeypatched helpers out of the module-level caches."""

    wyckoff_analysis._match_cluster.cache_clear()
    spglib_compat.clear_symmetry_operations_cache()
    yield
    wyckoff_analysis._match_cluster.cache_clear()
    spglib_compat.clear_symmetry_operations_cache()


def _bcc_six_b_cluster():
    host, sites, clusters = _case("bcc", "connected")
    six_b = [cluster for cluster in clusters if cluster.member_indexes == (8, 9)]
    assert len(six_b) == 1
    return host, sites, six_b


@pytest.mark.usefixtures("fresh_wyckoff_caches")
def test_wyckoff_assignment_labels_only_the_best_ranked_candidate(monkeypatch) -> None:
    host, sites, cluster = _bcc_six_b_cluster()
    calls: list[int] = []
    original_label = wyckoff_analysis._label_candidate

    def counting_label(host_cell, orbit, *, symprec):
        calls.append(len(orbit))
        return original_label(host_cell, orbit, symprec=symprec)

    monkeypatch.setattr(wyckoff_analysis, "_label_candidate", counting_label)

    assignments = assign_cluster_wyckoff_sites(sites, cluster, host, match_tolerance_ang=0.25)

    assert assignments[0].match.label == "6b"
    assert calls == [6]


@pytest.mark.usefixtures("fresh_wyckoff_caches")
def test_wyckoff_assignment_falls_back_to_next_ranked_candidate_when_labelling_fails(
    monkeypatch,
) -> None:
    host, sites, cluster = _bcc_six_b_cluster()
    original_label = wyckoff_analysis._label_candidate

    def refuse_six_fold_orbits(host_cell, orbit, *, symprec):
        if len(orbit) == 6:
            return None
        return original_label(host_cell, orbit, symprec=symprec)

    monkeypatch.setattr(wyckoff_analysis, "_label_candidate", refuse_six_fold_orbits)

    assignments = assign_cluster_wyckoff_sites(sites, cluster, host, match_tolerance_ang=0.25)

    match = assignments[0].match
    assert match.matched is True
    assert match.multiplicity is not None and match.multiplicity > 6
    assert match.max_distance_ang is not None and match.max_distance_ang <= 0.25


@pytest.mark.usefixtures("fresh_wyckoff_caches")
def test_wyckoff_assignment_is_unmatched_when_no_candidate_can_be_labelled(monkeypatch) -> None:
    host, sites, cluster = _bcc_six_b_cluster()
    monkeypatch.setattr(
        wyckoff_analysis, "_label_candidate", lambda host_cell, orbit, *, symprec: None
    )

    assignments = assign_cluster_wyckoff_sites(sites, cluster, host, match_tolerance_ang=0.25)

    assert assignments[0].match.matched is False
    assert "No unoccupied Wyckoff position" in assignments[0].match.warnings[0]


@pytest.mark.usefixtures("fresh_wyckoff_caches")
def test_wyckoff_assignment_reports_unavailable_symmetry_when_spglib_fails(monkeypatch) -> None:
    host, sites, cluster = _bcc_six_b_cluster()
    monkeypatch.setattr(spglib_compat, "get_crystal_symmetry", lambda cell, *, symprec: None)
    # Clustering the fixture sites cached the host's real operations; the shared cache must forget them.
    spglib_compat.clear_symmetry_operations_cache()

    assignments = assign_cluster_wyckoff_sites(sites, cluster, host, match_tolerance_ang=0.25)

    assert assignments[0].match.matched is False
    assert "spglib" in assignments[0].match.warnings[0]


# --- Symmetry loci, glide/screw rejection, Wyckoff labelling & orbit symmetrisation ---


def _oblique_p_bar_1_host() -> Structure:
    """Synthetic strongly sheared triclinic P-1 host (inversion only)."""

    return Structure(
        label="Triclinic P-1",
        lattice_vectors=[[4.0, 0.0, 0.0], [3.6, 2.0, 0.0], [1.2, 0.5, 3.8]],
        species=["Si", "O", "O"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.21, 0.34, 0.17],
            [0.79, 0.66, 0.83],
        ],
    )


def test_glide_and_screw_operations_are_rejected_in_constraints_pair_screen_and_loci() -> None:
    host = _rutile_host()
    rotations, translations = _host_operations(host)
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    point = np.array([0.12, 0.27, 0.41])

    inconsistent_ops: list[tuple[np.ndarray, np.ndarray]] = []
    consistent_mirror: tuple[np.ndarray, np.ndarray] | None = None
    for rot, trans in zip(rotations, translations, strict=True):
        matrix = rot - np.eye(3)
        zero_rows = np.linalg.norm(matrix, axis=-1) <= 1e-12
        if np.any(zero_rows & (np.abs(trans - np.round(trans)) > 1e-8)):
            inconsistent_ops.append((rot, trans))
        elif np.allclose(rot, np.diag([1.0, 1.0, -1.0])) and np.allclose(trans, 0.0):
            consistent_mirror = (rot, trans)

    # P4_2/mnm has 4_2 screw and n-glide operations with no fixed points.
    assert len(inconsistent_ops) >= 4
    assert consistent_mirror is not None

    for op in inconsistent_ops:
        assert _project_to_constraints(point, (op,)) is None
        assert project_to_symmetry_locus(point, (op,), lattice) is None
        assert (
            _screen_operation_pairs(point, (op, consistent_mirror), lattice, cutoff_ang=2.0) == []
        )


def test_project_to_symmetry_locus_covers_all_dimensions_with_orthonormal_cartesian_bases() -> None:
    host = _gdru2si2_host()
    ops = symmetry_operations(spglib_cell(host), symprec=1e-3)
    assert ops is not None
    rots, trans = ops
    lattice = np.asarray(host.lattice_vectors, dtype=float)

    mirror_z = (np.diag([1.0, 1.0, -1.0]), np.zeros(3))
    rot_c4z = (
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.zeros(3),
    )
    inversion = (-np.eye(3), np.zeros(3))
    identity = (np.eye(3), np.zeros(3))

    cases = [
        (3, [identity], (0.13, 0.24, 0.37)),
        (2, [mirror_z], (0.13, 0.24, 0.46)),
        (1, [rot_c4z], (0.04, 0.03, 0.37)),
        (0, [inversion], (0.48, 0.02, 0.01)),
        (0, [rot_c4z, mirror_z], (0.04, 0.03, 0.46)),
    ]
    for expected_dim, selected_ops, reference in cases:
        locus = project_to_symmetry_locus(reference, selected_ops, lattice)
        assert isinstance(locus, SymmetryLocus)
        assert locus.dimension == expected_dim
        assert locus.basis_cartesian.shape == (expected_dim, 3)
        assert locus.constraint_normals_cartesian.shape == (3 - expected_dim, 3)
        if expected_dim > 0:
            np.testing.assert_allclose(
                locus.basis_cartesian @ locus.basis_cartesian.T, np.eye(expected_dim), atol=1e-12
            )
        if expected_dim < 3:
            np.testing.assert_allclose(
                locus.constraint_normals_cartesian @ locus.constraint_normals_cartesian.T,
                np.eye(3 - expected_dim),
                atol=1e-12,
            )
        if 0 < expected_dim < 3:
            np.testing.assert_allclose(
                locus.basis_cartesian @ locus.constraint_normals_cartesian.T,
                np.zeros((expected_dim, 3 - expected_dim)),
                atol=1e-12,
            )
        # Moving along any tangent vector keeps the point invariant under every op.
        pos_frac = np.asarray(locus.fractional_position, dtype=float)
        for rot, t_vec in selected_ops:
            assert nearest_image_distance(rot @ pos_frac + t_vec, pos_frac, lattice) < 1e-12
        for tangent in locus.basis_cartesian:
            shifted_cart = np.asarray(locus.cartesian_position_ang) + 0.37 * tangent
            shifted_frac = shifted_cart @ np.linalg.inv(lattice)
            for rot, t_vec in selected_ops:
                assert (
                    nearest_image_distance(rot @ shifted_frac + t_vec, shifted_frac, lattice)
                    < 1e-12
                )
    # Pure non-zero translation has no fixed points.
    assert (
        project_to_symmetry_locus(
            (0.1, 0.2, 0.3), [(np.eye(3), np.array([0.5, 0.5, 0.5]))], lattice
        )
        is None
    )
    assert len(rots) == 32 and len(trans) == 32


def test_project_to_symmetry_locus_finds_true_cartesian_nearest_branch_in_oblique_p_bar_1() -> None:
    host = _oblique_p_bar_1_host()
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    inversion = (-np.eye(3), np.zeros(3))
    point = (0.26, 0.26, 0.02)

    locus = project_to_symmetry_locus(point, [inversion], lattice)
    assert locus is not None
    assert locus.dimension == 0

    # Compare against all 8 inversion centres in [0, 1)^3 using true Cartesian nearest-image distance.
    centres = [(i * 0.5, j * 0.5, k * 0.5) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    distances = [nearest_image_distance(point, centre, lattice) for centre in centres]
    best_centre = centres[int(np.argmin(distances))]
    best_distance = min(distances)

    # Naive round(-2 * point) = (-1, -1, 0) gives (0.5, 0.5, 0.0), which is much farther in this sheared cell.
    naive_distance = nearest_image_distance(point, (0.5, 0.5, 0.0), lattice)
    assert best_distance + 0.5 < naive_distance
    assert locus.fractional_position == pytest.approx(best_centre, abs=1e-12)
    assert locus.distance_ang == pytest.approx(best_distance, abs=1e-12)


def test_project_to_symmetry_locus_projects_orthogonally_in_non_orthogonal_fcc_metric() -> None:
    host = _fcc_primitive_host()
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    rots, trans = _host_operations(host)
    # Pick the 2-fold axis passing near (0.1, 0.3, 0.2) where fractional projection gave (1/6, 1/3, 1/6) at 0.1903 A.
    point = (0.1, 0.3, 0.2)
    loci = [
        project_to_symmetry_locus(point, [(rot, t_vec)], lattice)
        for rot, t_vec in zip(rots, trans, strict=True)
        if not np.allclose(rot, np.eye(3))
    ]
    axis_loci = [loc for loc in loci if loc is not None and loc.dimension == 1]
    best = min(axis_loci, key=lambda loc: loc.distance_ang)
    # True Cartesian orthogonal projection onto the 12g axis is (0.15, 0.35, 0.15) at 0.1805 A (< 0.1903 A).
    assert best.fractional_position == pytest.approx((0.15, 0.35, 0.15), abs=1e-12)
    assert best.distance_ang == pytest.approx(0.1805, abs=1e-6)
    delta_cart = fractional_to_cartesian(
        np.asarray(best.fractional_position) - np.asarray(point), lattice
    )
    # Projection displacement is strictly perpendicular to the 1D locus tangent.
    assert abs(float(np.dot(delta_cart, best.basis_cartesian[0]))) < 1e-12


def test_wyckoff_label_for_position_labels_special_general_and_occupied_sites() -> None:
    rutile = _rutile_host()
    special = wyckoff_label_for_position(rutile, (0.5, 0.0, 0.0))
    assert special.matched is True
    assert special.label == "4c"
    assert special.special is True
    assert special.occupied is False

    general = wyckoff_label_for_position(rutile, (0.12, 0.27, 0.41))
    assert general.matched is True
    assert general.label == "16k"
    assert general.special is False
    assert general.occupied is False

    occupied = wyckoff_label_for_position(rutile, (0.0, 0.0, 0.0))
    assert occupied.matched is True
    assert occupied.occupied is True
    assert occupied.label == "2a"

    p_bar_1 = _oblique_p_bar_1_host()
    inv_site = wyckoff_label_for_position(p_bar_1, (0.5, 0.0, 0.0))
    assert inv_site.matched is True
    assert inv_site.space_group_number == 2
    assert inv_site.special is True
    assert inv_site.occupied is False


def _max_symmetry_discrepancy_ang(
    structure: Structure,
    operations: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    lattice = np.asarray(structure.lattice_vectors, dtype=float)
    frac = np.asarray(structure.fractional_positions, dtype=float)
    species = list(structure.species)
    worst = 0.0
    for rot, trans in operations:
        mapped = frac @ rot.T + trans
        for index, label in enumerate(species):
            same = [i for i, sp in enumerate(species) if sp == label]
            dists = nearest_image_distance_matrix(mapped[index : index + 1], frac[same], lattice)[0]
            worst = max(worst, float(np.min(dists)))
    return worst


def test_symmetrize_structure_orbit_averages_host_partners_without_collapsing_onto_muon_mirror() -> (
    None
):
    # Two Si host partners straddling the x = 0.5 mirror plane plus a muon slightly off x = 0.5.
    noisy = Structure(
        label="Noisy host+muon",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si", "Si", "Si", "H:mu"],
        fractional_positions=[
            [0.24, 0.11, 0.01],  # partner of atom 1 across x = 0.5
            [0.74, 0.09, 0.99],  # crosses z = 0 boundary!
            [0.01, 0.51, 0.50],  # near x = 0 mirror image (self-partner)
            [0.99, 0.50, 0.50],  # wait: pair (2, 3) across x = 0!
            [0.515, 0.25, 0.25],  # muon near x = 0.5 mirror
        ],
    )
    mirror_x = (np.diag([-1.0, 1.0, 1.0]), np.zeros(3))
    sym = symmetrize_structure_to_operations(noisy, [mirror_x])

    # Muon sits strictly on the x = 0.5 mirror plane.
    assert sym.fractional_positions[4][0] == pytest.approx(0.5, abs=1e-13)
    # Off-mirror host partners (0, 1) were orbit-averaged to x = 0.25 and x = 0.75 (NOT collapsed to x = 0.5!).
    assert sym.fractional_positions[0][0] == pytest.approx(0.25, abs=1e-13)
    assert sym.fractional_positions[1][0] == pytest.approx(0.75, abs=1e-13)
    # Their y and z coordinates (straddling z = 0!) were orbit-averaged cleanly.
    assert sym.fractional_positions[0][1] == pytest.approx(0.10, abs=1e-13)
    assert sym.fractional_positions[1][1] == pytest.approx(0.10, abs=1e-13)
    assert sym.fractional_positions[0][2] == pytest.approx(0.0, abs=1e-13)
    assert sym.fractional_positions[1][2] == pytest.approx(0.0, abs=1e-13)
    # Symmetry discrepancy across host + muon is well below 1e-13 A.
    assert _max_symmetry_discrepancy_ang(sym, [mirror_x]) < 1e-13


def test_symmetrize_structure_filters_magnetic_and_muonium_spin_flipping_operations() -> None:
    # Antiferromagnetic CoF2 (P4_2/mnm) with a slightly noisy muon near (0.5, 0.0, 0.25) (4d-like site
    # with -4.. / 2-fold ops that swap Co_1(+3) <-> Co_2(-3), plus spin-preserving ops).
    base = _cof2_host()
    ops = symmetry_operations(spglib_cell(base), symprec=1e-3)
    assert ops is not None
    rots, trans = ops
    lattice = np.asarray(base.lattice_vectors, dtype=float)
    site_4d = np.array([0.0, 0.5, 0.25])
    # Collect the full crystal stabiliser of 4d in P4_2/mnm (order 4: E, C2z, S4, S4^3).
    stab_ops = [
        (rot, t_vec)
        for rot, t_vec in zip(rots, trans, strict=True)
        if nearest_image_distance(rot @ site_4d + t_vec, site_4d, lattice) < 1e-4
    ]
    assert len(stab_ops) == 4

    # Perturb positions slightly and attach AFM host spins [+3, -3, 0, 0, 0, 0] + muonium spin +1.0.
    noisy_positions = [list(pos) for pos in base.fractional_positions]
    noisy_positions[2][0] += 0.004  # F1
    noisy_positions[4][2] += 0.005  # F3 (swapped with F1 by S4, which also swaps Co1 <-> Co2)
    noisy_positions.append([0.006, 0.495, 0.254])  # muon slightly off 4d
    afm_muonium = Structure(
        label="AFM CoF2 + Mu",
        lattice_vectors=base.lattice_vectors,
        species=[*base.species, "H:mu"],
        fractional_positions=noisy_positions,
        properties={"atomic_spins": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
    )

    # With preserve_muon_spin=False (diamagnetic mu+): all 4 ops (including Co1<->Co2 S4 spin-flippers) survive.
    kept_diamag = filter_spin_preserving_operations(afm_muonium, stab_ops, preserve_muon_spin=False)
    assert len(kept_diamag) == 4
    sym_diamag = symmetrize_structure_to_operations(afm_muonium, stab_ops, preserve_muon_spin=False)
    assert _max_symmetry_discrepancy_ang(sym_diamag, list(kept_diamag)) < 1e-13
    # Under full S4 stabiliser, muon is pinned in all 3 coordinates to (0, 0.5, 0.25).
    assert sym_diamag.fractional_positions[-1] == pytest.approx([0.0, 0.5, 0.25], abs=1e-13)

    # With preserve_muon_spin=True (open-shell spin-seeded muonium): spin-flipping S4 ops are excluded,
    # leaving only the spin-preserving subgroup {E, C2z} (order 2, z remains free!).
    kept_muonium = filter_spin_preserving_operations(afm_muonium, stab_ops, preserve_muon_spin=True)
    assert len(kept_muonium) == 2
    sym_muonium = symmetrize_structure_to_operations(afm_muonium, stab_ops, preserve_muon_spin=True)
    assert _max_symmetry_discrepancy_ang(sym_muonium, list(kept_muonium)) < 1e-13
    # Under {E, C2z}, x and y snap to (0, 0.5) while z keeps its unflipped coordinate 0.254!
    assert sym_muonium.fractional_positions[-1][:2] == pytest.approx([0.0, 0.5], abs=1e-13)
    assert sym_muonium.fractional_positions[-1][2] == pytest.approx(0.254, abs=1e-12)

    # Ferrimagnetic host [+3, -1] excludes Co1<->Co2 swap even when preserve_muon_spin=False.
    ferri = Structure(
        label="Ferri CoF2 + mu+",
        lattice_vectors=base.lattice_vectors,
        species=[*base.species, "H:mu"],
        fractional_positions=noisy_positions,
        properties={"atomic_spins": [3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    )
    kept_ferri = filter_spin_preserving_operations(ferri, stab_ops, preserve_muon_spin=False)
    assert len(kept_ferri) == 2


def test_symmetrize_structure_in_oblique_p_bar_1_achieves_sub_1e13_discrepancy() -> None:
    base = _oblique_p_bar_1_host()
    noisy_positions = [
        [0.002, 0.998, 0.001],  # Si near inversion centre (0, 0, 0)
        [0.214, 0.343, 0.168],  # O partner 1
        [0.791, 0.662, 0.829],  # O partner 2 (inverted partner of atom 1)
        [0.504, 0.996, 0.003],  # muon near (0.5, 0, 0)
    ]
    noisy = Structure(
        label="Noisy P-1",
        lattice_vectors=base.lattice_vectors,
        species=[*base.species, "H:mu"],
        fractional_positions=noisy_positions,
    )
    inversion = (-np.eye(3), np.zeros(3))
    sym = symmetrize_structure_to_operations(noisy, [inversion])

    assert sym.fractional_positions[0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-13)
    assert sym.fractional_positions[3] == pytest.approx([0.5, 0.0, 0.0], abs=1e-13)
    # O partners are orbit-averaged (NOT collapsed onto (0.5, 0, 0) or (0, 0, 0)!).
    assert sym.fractional_positions[1][0] == pytest.approx(0.2115, abs=1e-12)
    assert sym.fractional_positions[2][0] == pytest.approx(0.7885, abs=1e-12)
    assert _max_symmetry_discrepancy_ang(sym, [inversion]) < 1e-13


def test_assign_cluster_wyckoff_sites_rejects_glide_and_screw_false_fixed_loci() -> None:
    # In P4_2/mnm rutile, (0.12, 0.27, 0.41) sits 0.092 A from the false y = 0.25 n-glide
    # plane (well inside match_tolerance_ang = 0.25 A). Public assign_cluster_wyckoff_sites
    # must reject glide/screw branches and keep the general 16k position untouched.
    host = _rutile_host()
    sites = [_site(host, 0, (0.12, 0.27, 0.41))]
    clusters = [_singleton(sites, 0)]

    assignments = assign_cluster_wyckoff_sites(
        sites, clusters, host, match_tolerance_ang=0.25, occupancy_tolerance_ang=0.05
    )

    assert len(assignments) == 1
    match = assignments[0].match
    assert match.matched is True
    assert match.label == "16k"
    assert match.special is False
    assert match.max_distance_ang == pytest.approx(0.0, abs=1e-12)
    assert match.fractional_position == pytest.approx((0.12, 0.27, 0.41), abs=1e-12)


def test_project_to_symmetry_locus_finds_nearest_fixed_point_on_strongly_sheared_cell() -> None:
    # Strongly sheared cell where componentwise rounding misses the nearest inversion centre:
    # point = (0, 0.2, 0) has Cartesian r = (1.6, 0.2, 0), so the nearest inversion centre is
    # (1.5, 0, 0) -> wrapped (0.5, 0, 0) at distance sqrt(0.1^2 + 0.2^2) = sqrt(0.05) A
    # (shift n = (-3, 0, 0), outside n0 + {-1, 0, +1}^3!).
    sheared_lattice = np.array(
        [[1.0, 0.0, 0.0], [8.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    inversion = (-np.eye(3), np.zeros(3))
    mirror_z = (np.diag([1.0, 1.0, -1.0]), np.zeros(3))

    locus = project_to_symmetry_locus((0.0, 0.2, 0.0), [inversion], sheared_lattice)
    assert locus is not None
    assert locus.dimension == 0
    assert locus.fractional_position == pytest.approx((0.5, 0.0, 0.0), abs=1e-12)
    assert locus.distance_ang == pytest.approx(float(np.sqrt(0.05)), abs=1e-12)

    # Multi-operation intersection on the same sheared cell also finds the exact nearest point.
    joint = project_to_symmetry_locus((0.0, 0.2, 0.15), [mirror_z, inversion], sheared_lattice)
    assert joint is not None
    assert joint.dimension == 0
    assert joint.fractional_position == pytest.approx((0.5, 0.0, 0.0), abs=1e-12)
    assert joint.distance_ang == pytest.approx(float(np.sqrt(0.05 + 0.15**2)), abs=1e-12)


def test_wyckoff_label_for_position_keeps_multiplicity_and_letter_from_same_orbit() -> None:
    rutile = _rutile_host()

    # Point 0.03 A from the 2a Ti atom at (0, 0, 0): occupied under occupancy_tolerance_ang=0.05,
    # yet clearly distinct from (0, 0, 0) at symprec=1e-3 -> labels its own 16k orbit (never "16a"!).
    near_host = wyckoff_label_for_position(
        rutile, (0.004, 0.003, 0.005), symprec=1e-3, occupancy_tolerance_ang=0.05
    )
    assert near_host.matched is True
    assert near_host.occupied is True
    assert near_host.label == "16k"
    assert near_host.multiplicity == 16
    assert near_host.letter == "k"
    assert near_host.special is False

    # Point overlapping the 2a Ti atom within symprec falls back to the host atom's own 2a orbit
    # (multiplicity 2 and letter "a" both from the same orbit, never "16a").
    on_host_noisy = wyckoff_label_for_position(
        rutile, (0.00005, 0.00005, 0.00005), symprec=1e-3, occupancy_tolerance_ang=0.05
    )
    assert on_host_noisy.matched is True
    assert on_host_noisy.occupied is True
    assert on_host_noisy.label == "2a"
    assert on_host_noisy.multiplicity == 2
    assert on_host_noisy.letter == "a"
    assert on_host_noisy.special is True

    # Fine symprec=1e-6 resolves a point 8e-5 A off (0, 0, 0) as its own 16k general orbit
    # regardless of occupancy_tolerance_ang (occupied flag stays independent of Wyckoff label).
    for occ_tol, expected_occupied in ((0.05, True), (0.0, False)):
        fine_near = wyckoff_label_for_position(
            rutile,
            (0.00001, 0.000012, 0.000018),
            symprec=1e-6,
            occupancy_tolerance_ang=occ_tol,
        )
        assert fine_near.matched is True
        assert fine_near.occupied is expected_occupied
        assert fine_near.label == "16k"
        assert fine_near.multiplicity == 16
        assert fine_near.letter == "k"
        assert fine_near.special is False


def test_wyckoff_label_for_position_uses_conventional_multiplicity_on_primitive_fcc() -> None:
    fcc = _fcc_primitive_host()

    cu_4a = wyckoff_label_for_position(fcc, (0.0, 0.0, 0.0))
    assert cu_4a.matched is True
    assert cu_4a.occupied is True
    assert cu_4a.label == "4a"
    assert cu_4a.multiplicity == 4
    assert cu_4a.letter == "a"
    assert cu_4a.special is True

    oct_4b = wyckoff_label_for_position(fcc, (0.5, 0.5, 0.5))
    assert oct_4b.matched is True
    assert oct_4b.occupied is False
    assert oct_4b.label == "4b"
    assert oct_4b.multiplicity == 4
    assert oct_4b.letter == "b"
    assert oct_4b.special is True

    tet_8c = wyckoff_label_for_position(fcc, (0.25, 0.25, 0.25))
    assert tet_8c.matched is True
    assert tet_8c.occupied is False
    assert tet_8c.label == "8c"
    assert tet_8c.multiplicity == 8
    assert tet_8c.letter == "c"
    assert tet_8c.special is True

    gen_192l = wyckoff_label_for_position(fcc, (0.13, 0.27, 0.41))
    assert gen_192l.matched is True
    assert gen_192l.occupied is False
    assert gen_192l.label == "192l"
    assert gen_192l.multiplicity == 192
    assert gen_192l.letter == "l"
    assert gen_192l.special is False


def test_filter_spin_preserving_operations_reads_all_collinear_magnetic_metadata() -> None:
    base = _cof2_host()
    ops = symmetry_operations(spglib_cell(base), symprec=1e-3)
    assert ops is not None
    rots, trans = ops
    lattice = np.asarray(base.lattice_vectors, dtype=float)
    site_4d = np.array([0.0, 0.5, 0.25])
    stab_ops = [
        (rot, t_vec)
        for rot, t_vec in zip(rots, trans, strict=True)
        if nearest_image_distance(rot @ site_4d + t_vec, site_4d, lattice) < 1e-4
    ]
    assert len(stab_ops) == 4
    positions = [*base.fractional_positions, [0.0, 0.5, 0.25]]
    species = [*base.species, "H:mu"]

    # 1. initial_magnetic_moments property.
    with_init_moments = Structure(
        label="CoF2 init moments",
        lattice_vectors=base.lattice_vectors,
        species=species,
        fractional_positions=positions,
        properties={"initial_magnetic_moments": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
    )
    assert (
        len(filter_spin_preserving_operations(with_init_moments, stab_ops, preserve_muon_spin=True))
        == 2
    )

    # 2. Collinear z-axis magnetic_structure.moments.
    with_mag_z = Structure(
        label="CoF2 mag z",
        lattice_vectors=base.lattice_vectors,
        species=species,
        fractional_positions=positions,
        properties={
            "magnetic_structure": {
                "moments": [
                    {"atom_index": 0, "vector": [0.0, 0.0, 3.0]},
                    {"atom_index": 1, "vector": [0.0, 0.0, -3.0]},
                ]
            }
        },
    )
    assert (
        len(filter_spin_preserving_operations(with_mag_z, stab_ops, preserve_muon_spin=True)) == 2
    )

    # 3. Collinear x-axis magnetic_structure.moments (z component is zero).
    with_mag_x = Structure(
        label="CoF2 mag x",
        lattice_vectors=base.lattice_vectors,
        species=species,
        fractional_positions=positions,
        properties={
            "magnetic_structure": {
                "moments": [
                    {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                    {"atom_index": 1, "vector": [-3.0, 0.0, 0.0]},
                ]
            }
        },
    )
    assert (
        len(filter_spin_preserving_operations(with_mag_x, stab_ops, preserve_muon_spin=True)) == 2
    )

    # 4. Non-collinear magnetic_structure.moments returns None for scalar collinear spins.
    with_noncollinear = Structure(
        label="CoF2 noncollinear",
        lattice_vectors=base.lattice_vectors,
        species=species,
        fractional_positions=positions,
        properties={
            "magnetic_structure": {
                "moments": [
                    {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                    {"atom_index": 1, "vector": [0.0, 3.0, 0.0]},
                ]
            }
        },
    )
    assert (
        len(filter_spin_preserving_operations(with_noncollinear, stab_ops, preserve_muon_spin=True))
        == 4
    )


def test_symmetrize_structure_prunes_non_closed_spin_tolerance_matches_to_closed_subgroup() -> None:
    # 4 Fe atoms in a square around (0.5, 0.5, 0.5) with spins [2.00, 1.94, 1.88, 1.94] and
    # spin_relative_tolerance=0.05 (atol=0.10): C4 and C4^3 each pass (max diff 0.06 <= 0.10),
    # while C2 = C4^2 fails (max diff 0.12 > 0.10)! Including mirror_z (exact 0.00 spin error)
    # gives a non-closed filtered set that must prune to the closed subgroup {E, mirror_z}.
    noisy = Structure(
        label="Borderline C4 + mz",
        lattice_vectors=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        species=["Fe", "Fe", "Fe", "Fe", "H:mu"],
        fractional_positions=[
            [0.70, 0.50, 0.51],
            [0.50, 0.70, 0.49],
            [0.30, 0.50, 0.52],
            [0.50, 0.30, 0.48],
            [0.50, 0.50, 0.51],
        ],
        properties={"atomic_spins": [2.00, 1.94, 1.88, 1.94, 0.0]},
    )
    rot_c4 = (
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([1.0, 0.0, 0.0]),
    )
    mirror_z = (np.diag([1.0, 1.0, -1.0]), np.zeros(3))

    sym = symmetrize_structure_to_operations(
        noisy, [rot_c4, mirror_z], spin_relative_tolerance=0.05
    )

    # Every atom sits strictly on z = 0.5 (the retained closed subgroup {E, mirror_z}) while
    # keeping its distinct xy position (never partially scrambled by non-closed C4/C4^3!).
    assert _max_symmetry_discrepancy_ang(sym, [mirror_z]) < 1e-13
    for index in range(len(sym.species)):
        assert sym.fractional_positions[index][2] == pytest.approx(0.5, abs=1e-13)
    assert sym.fractional_positions[0][:2] == pytest.approx([0.70, 0.50], abs=1e-12)
    assert sym.fractional_positions[2][:2] == pytest.approx([0.30, 0.50], abs=1e-12)


def test_filter_and_symmetrize_refuse_operations_swapping_distinct_castep_species() -> None:
    structure = Structure(
        label="fe_ab",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe:A", "Fe:B", "H:mu"],
        fractional_positions=[
            [0.1, 0.2, 0.3],
            [0.9, 0.8, 0.7],
            [0.5, 0.5, 0.5],
        ],
    )
    identity = (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    inversion = (-np.eye(3, dtype=float), np.zeros(3, dtype=float))

    kept = filter_spin_preserving_operations(structure, [identity, inversion])
    assert len(kept) == 1
    assert np.allclose(kept[0][0], np.eye(3))

    sym = symmetrize_structure_to_operations(structure, [identity, inversion])
    assert sym.fractional_positions[0] == pytest.approx([0.1, 0.2, 0.3], abs=1e-12)
    assert sym.fractional_positions[1] == pytest.approx([0.9, 0.8, 0.7], abs=1e-12)
    assert sym.fractional_positions[2] == pytest.approx([0.5, 0.5, 0.5], abs=1e-12)


# Finding symmetry operations modulo lattice translations.


def _cubic_operations_about_cube_centre() -> list[tuple[np.ndarray, np.ndarray]]:
    """The 48 operations of m-3m about (1/2, 1/2, 1/2): what staging a transition state at
    a cube centre closes."""

    operations = []
    for columns in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            rotation = np.zeros((3, 3))
            rotation[range(3), columns] = signs
            operations.append(_about_cube_centre(rotation))
    return operations


def _about_cube_centre(rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = np.full(3, 0.5)
    return rotation, centre - rotation @ centre


def _noisy_cubic_muon_cell() -> Structure:
    return Structure(
        label="Cubic Si + mu",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.003, 0.998, 0.001], [0.502, 0.497, 0.501]],
    )


def _afm_cof2_muon_cell() -> tuple[Structure, list[tuple[np.ndarray, np.ndarray]]]:
    """Antiferromagnetic CoF2 with a muon near 4d, and its 16 space-group operations."""

    host = _cof2_host()
    ops = symmetry_operations(spglib_cell(host), symprec=1e-3)
    assert ops is not None
    positions = [list(position) for position in host.fractional_positions]
    positions[2][0] += 0.004
    positions.append([0.006, 0.495, 0.254])
    structure = Structure(
        label="AFM CoF2 + Mu",
        lattice_vectors=host.lattice_vectors,
        species=[*host.species, "H:mu"],
        fractional_positions=positions,
        properties={"atomic_spins": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
    )
    return structure, [(np.array(rot), np.array(trans)) for rot, trans in zip(*ops, strict=True)]


def _cubic_results() -> list[object]:
    operations = _cubic_operations_about_cube_centre()
    # C4z, C3 about [111] and inversion: the closure finds the other 45 in its own order.
    generators = [
        _about_cube_centre(np.array(rotation, dtype=float))
        for rotation in (
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            -np.eye(3),
        )
    ]
    closed = wyckoff_analysis._close_operation_group(generators)
    # Drop every fifth operation so the pruning has inverses and products to find missing.
    entries = [
        (operation, [index], (0.37 * index) % 1.0)
        for index, operation in enumerate(closed)
        if index == 0 or index % 5
    ]
    structure = _noisy_cubic_muon_cell()
    return [
        closed,
        wyckoff_analysis._prune_to_closed_subgroup(entries),
        symmetrize_structure_to_operations(structure, operations),
    ]


def _magnetic_results() -> list[object]:
    structure, operations = _afm_cof2_muon_cell()
    results: list[object] = [wyckoff_analysis._close_operation_group(operations)]
    for preserve_muon_spin in (False, True):
        results.append(
            wyckoff_analysis.closed_spin_preserving_subgroup(
                structure, operations, preserve_muon_spin=preserve_muon_spin
            )
        )
    return results


def _tolerance_edge_results() -> list[int | None]:
    """Targets at and around the edges of the comparison, each found in a small group."""

    def rotation(entry: tuple[int, int], value: float, base: float = 1.0) -> np.ndarray:
        matrix = np.diag([base, 1.0, 1.0])
        matrix[entry] = value
        return matrix

    zero = np.zeros(3)
    lookup = wyckoff_analysis._OperationLookup(
        [
            (np.eye(3), zero),
            (rotation((0, 0), 3.0), zero),
            (rotation((2, 2), np.inf), zero),
            (rotation((2, 2), np.nan), zero),
        ]
    )
    targets = [
        # The absolute term alone, where the target's entry is zero, and just past it.
        (rotation((0, 1), 1e-6), zero),
        (rotation((0, 1), 1.0001e-6), zero),
        # The relative term uses the target's entry: the same distance passes above 3, fails below.
        (rotation((0, 0), 3.0 + 3.1e-5), zero),
        (rotation((0, 0), 3.0 - 3.1e-5), zero),
        (rotation((0, 0), 1.0 + 1.1e-5), zero),
        (rotation((0, 0), 1.0 + 1.2e-5), zero),
        # Translations modulo the lattice, at and past the tolerance.
        (np.eye(3), np.array([1e-6, 0.0, 0.0])),
        (np.eye(3), np.array([1.0 - 1e-6, 0.0, -2.0])),
        (np.eye(3), np.array([2e-6, 0.0, 0.0])),
        # Non-finite entries: equal infinities are close, nothing else is.
        (rotation((2, 2), np.inf), zero),
        (rotation((2, 2), -np.inf), zero),
        (rotation((2, 2), np.nan), zero),
    ]
    return [lookup.find(target) for target in targets]


class _ScanLookup:
    """The plain scan the operation lookup replaces: the first operation in order that
    ``_same_operation_mod_lattice`` calls equal to the target. Vectorised over the stack
    with the same ``np.isclose`` and translation test, so it costs little."""

    def __init__(self, operations=()) -> None:
        self._operations = list(operations)
        self._stacks: tuple[np.ndarray, np.ndarray] | None = None

    def add(self, operation) -> None:
        self._operations.append(operation)
        self._stacks = None

    def find(self, target) -> int | None:
        if not self._operations:
            return None
        if self._stacks is None:
            self._stacks = (
                np.array([operation[0] for operation in self._operations]),
                np.array([operation[1] for operation in self._operations]),
            )
        rotations, translations = self._stacks
        delta = translations - target[1]
        same = np.isclose(rotations, target[0], atol=1e-6).all(axis=(1, 2)) & np.all(
            np.abs(delta - np.rint(delta)) <= 1e-6, axis=1
        )
        hits = np.flatnonzero(same)
        return int(hits[0]) if hits.size else None


def _assert_identical(found: object, expected: object) -> None:
    if isinstance(found, Structure):
        assert isinstance(expected, Structure)
        assert found.species == expected.species
        assert np.array_equal(found.fractional_positions, expected.fractional_positions)
    elif isinstance(found, np.ndarray):
        assert np.array_equal(found, expected)
    elif isinstance(found, (list, tuple)):
        assert isinstance(expected, (list, tuple))
        assert len(found) == len(expected)
        for found_item, expected_item in zip(found, expected, strict=True):
            _assert_identical(found_item, expected_item)
    else:
        assert found == expected


@pytest.mark.parametrize("results", [_cubic_results, _magnetic_results, _tolerance_edge_results])
def test_operations_are_found_as_a_scan_of_the_group_finds_them(monkeypatch, results) -> None:
    # The closed group (in order), the pruned subgroup, the spin-preserving subgroup, the
    # symmetrised structure and the verdicts at the tolerance edges are exactly what a
    # scan of every operation with ``np.allclose``'s test gives.
    found = results()
    monkeypatch.setattr(wyckoff_analysis, "_OperationLookup", _ScanLookup)
    _assert_identical(found, results())


def test_a_rotation_off_the_integers_is_compared_with_every_operation() -> None:
    oblique_turn = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    near_identity = np.eye(3) + 5e-7
    lookup = wyckoff_analysis._OperationLookup(
        [(np.eye(3), np.zeros(3)), (oblique_turn, np.zeros(3))]
    )
    # Off the integers, both ways: found by comparing with everything, in order.
    assert lookup.find((oblique_turn, np.array([1.0, 0.0, -2.0]))) == 1
    lookup.add((near_identity + 0.3, np.zeros(3)))
    assert lookup.find((near_identity + 0.3, np.zeros(3))) == 2
    # Within tolerance of an integer rotation: the first equal operation, translation mod 1.
    assert lookup.find((near_identity, np.array([0.0, 1.0, 1e-7]))) == 0
    assert lookup.find((np.eye(3), np.array([0.5, 0.0, 0.0]))) is None


def test_staging_a_cubic_site_compares_few_operations(monkeypatch) -> None:
    # A scan of the 48-operation group made about 400,000 comparisons here.
    structure = _noisy_cubic_muon_cell()
    operations = _cubic_operations_about_cube_centre()
    calls = 0
    compare = wyckoff_analysis._same_operation_mod_lattice

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return compare(*args, **kwargs)

    monkeypatch.setattr(wyckoff_analysis, "_same_operation_mod_lattice", counted)
    symmetrized = symmetrize_structure_to_operations(structure, operations)
    assert len(wyckoff_analysis.closed_spin_preserving_subgroup(symmetrized, operations)) == 48
    assert calls < 20_000
