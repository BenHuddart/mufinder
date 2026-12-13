"""Evidence, provenance and order of transition-state candidates.

The probes are rutile CoF2 (P4_2/mnm, a = 4.695 Å, c = 3.18 Å, u = 0.303) in
undisplaced supercells, with hop endpoints in supercell-fractional coordinates.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science import energy_barriers as eb
from mufinder.science.energy_barriers import (
    CandidateEvidence,
    HopSymmetry,
    TransitionStateCandidate,
    discover_transition_state_candidates,
    distance_to_hop_segment_ang,
    enumerate_transition_state_candidates,
)
from tests.support.structures import host_structure, relaxed_muon_supercell
from tests.support.symmetry_hosts import cof2_host

COF2_SUPERCELL = (2, 2, 2)

#: name: (start, end) in supercell-fractional coordinates, and the two endpoints'
#: muon sites in host-fractional coordinates.
COF2_HOPS = {
    "along c": ((0.0, 0.25, 0.0), (0.0, 0.25, 0.25), (0.0, 0.5, 0.0), (0.0, 0.5, 0.5)),
    "along [110]": ((0.0, 0.25, 0.0), (0.25, 0.5, 0.0), (0.0, 0.5, 0.0), (0.5, 1.0, 0.0)),
    "generic to 4c": (
        (0.07, 0.21, 0.04),
        (0.0, 0.25, 0.25),
        (0.14, 0.42, 0.08),
        (0.0, 0.5, 0.5),
    ),
}


def _discover(name: str, **kwargs) -> eb.TransitionStateDiscovery:
    start, end, host_start, host_end = COF2_HOPS[name]
    host = cof2_host()
    return discover_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, host_start),
        product_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, host_end),
        start_fractional=start,
        end_fractional=end,
        **kwargs,
    )


@pytest.fixture(scope="module")
def cof2_discoveries() -> dict[str, eb.TransitionStateDiscovery]:
    return {name: _discover(name) for name in COF2_HOPS}


def test_exchange_is_tested_on_the_unwrapped_candidate_not_a_periodic_image() -> None:
    # A hop along c longer than the 2×2×1 supercell's c (4.77 Å against 3.18 Å),
    # crossing the cell boundary. The -4 operation at its midpoint (host 4d, z = 3/4)
    # swaps the two unwrapped endpoints; the 4d point at z = 1/4 is fixed by the same
    # rotation only modulo the supercell's c, on another branch of its fixed set, so it
    # is not on this hop's exchange element.
    host = cof2_host()
    reactant = relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.0))
    product = relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.5))

    candidates = enumerate_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=product,
        start_fractional=(0.0, 0.25, 0.0),
        end_fractional=(0.0, 0.25, 1.5),
    )

    def _at(z: float) -> TransitionStateCandidate:
        return next(
            cand
            for cand in candidates
            if np.allclose(cand.unwrapped_fractional_position, (0.0, 0.25, z), atol=1e-6)
        )

    assert _at(0.75).exchanges_endpoints is True
    assert _at(0.25).exchanges_endpoints is False


def _assert_operations_hold(discovery: eb.TransitionStateDiscovery) -> None:
    start = np.asarray(discovery.candidates[0].start_fractional)
    end = np.asarray(discovery.candidates[0].end_fractional)
    lattice = np.asarray(
        relaxed_muon_supercell(cof2_host(), COF2_SUPERCELL, (0, 0.5, 0)).lattice_vectors
    )
    for cand in discovery.candidates:
        point = np.asarray(cand.unwrapped_fractional_position)
        for operation in cand.exchange_operations:
            assert operation.image(start) @ lattice == pytest.approx(end @ lattice, abs=1e-2)
            assert operation.image(end) @ lattice == pytest.approx(start @ lattice, abs=1e-2)
            assert operation.image(point) @ lattice == pytest.approx(point @ lattice, abs=1e-2)
        for operation in cand.endpoint_fixing_operations:
            assert operation.image(start) @ lattice == pytest.approx(start @ lattice, abs=1e-2)
            assert operation.image(end) @ lattice == pytest.approx(end @ lattice, abs=1e-2)
            assert operation.image(point) @ lattice == pytest.approx(point @ lattice, abs=1e-2)
            assert not np.allclose(operation.rotation, np.eye(3))


def test_the_lifted_operation_maps_the_endpoints_and_fixes_its_candidate(
    cof2_discoveries,
) -> None:
    _assert_operations_hold(cof2_discoveries["along [110]"])


def test_merging_duplicates_keeps_only_operations_verified_at_the_kept_position() -> None:
    # A loose merge tolerance folds distinct points together; an operation that fixed
    # a folded-in point must not be reported for the point that was kept.
    discovery = _discover("along [110]", dedup_tolerance_ang=1.7)

    assert any(len(cand.generating_methods) > 1 for cand in discovery.candidates)
    _assert_operations_hold(discovery)


def test_a_method_is_credited_only_to_the_point_it_found_not_a_periodic_image() -> None:
    # A hop along c over three 2×2×1 cells: points a whole cell apart are one wrapped
    # position, but only the one near the middle of the hop is IDPP's midpoint.
    host = cof2_host()
    discovery = discover_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.2)),
        product_structure=relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.32)),
        start_fractional=(0.0, 0.25, 0.2),
        end_fractional=(0.0, 0.25, 3.32),
    )

    midpoint_z = 0.5 * (0.2 + 3.32)
    for cand in discovery.candidates:
        if "idpp_midpoint" in cand.generating_methods:
            assert cand.unwrapped_fractional_position[2] == pytest.approx(midpoint_z, abs=0.5)


def test_the_tuple_api_still_fails_when_symmetry_cannot_be_determined(monkeypatch) -> None:
    monkeypatch.setattr(eb, "_path_symmetry_operations", lambda *_args, **_kwargs: None)
    start, end, host_start, host_end = COF2_HOPS["along c"]
    host = cof2_host()

    with pytest.raises(eb.EnergyBarrierError, match="Could not determine host symmetry"):
        enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, host_start),
            product_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, host_end),
            start_fractional=start,
            end_fractional=end,
        )


def test_the_probe_counts_and_positions_are_those_the_generators_give(cof2_discoveries) -> None:
    # The totals and positions are the generators'; merging only names more methods.
    totals = {name: len(d.candidates) for name, d in cof2_discoveries.items()}
    assert totals == {"along c": 7, "along [110]": 50, "generic to 4c": 20}
    methods = {
        name: dict(Counter(m for cand in d.candidates for m in cand.generating_methods))
        for name, d in cof2_discoveries.items()
    }
    assert methods == {
        "along c": {"symmetry_locus": 1, "wyckoff": 3, "voronoi_aperture": 5, "idpp_midpoint": 1},
        "along [110]": {
            "symmetry_locus": 2,
            "wyckoff": 11,
            "voronoi_aperture": 38,
            "idpp_midpoint": 1,
        },
        "generic to 4c": {"wyckoff": 11, "voronoi_aperture": 10, "idpp_midpoint": 1},
    }
    for discovery in cof2_discoveries.values():
        for cand in discovery.candidates:
            assert cand.source == cand.generating_methods[0]
            assert cand.exchanges_endpoints is bool(cand.exchange_operations)


def test_the_along_c_midpoint_keeps_its_symmetry_evidence_and_every_method(
    cof2_discoveries,
) -> None:
    discovery = cof2_discoveries["along c"]
    top = discovery.candidates[0]

    assert top.wyckoff_label == "4d"
    assert top.fractional_position == pytest.approx((0.0, 0.25, 0.125))
    assert top.evidence is CandidateEvidence.ENDPOINT_EXCHANGE
    assert top.endpoint_fixing_operations
    assert top.generating_methods == (
        "symmetry_locus",
        "wyckoff",
        "voronoi_aperture",
        "idpp_midpoint",
    )
    assert top.source == "symmetry_locus"
    assert top.idpp_linear_fallback is False
    assert discovery.hop_symmetry is HopSymmetry.CONSTRAINED


def test_candidates_are_ordered_by_collision_evidence_then_distance(cof2_discoveries) -> None:
    rank = list(CandidateEvidence)
    for discovery in cof2_discoveries.values():
        keys = [
            (
                cand.clearance_ang < eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG,
                rank.index(cand.evidence),
                round(float(cand.hop_distance_ang), 4),
                tuple(round(value, 6) for value in cand.fractional_position),
            )
            for cand in discovery.candidates
        ]
        assert keys == sorted(keys)


def test_equal_looking_candidates_are_ordered_by_position_not_rounding_noise() -> None:
    # The long hop along c in the 2×2×1 cell has mirror-image candidates whose x and y
    # differ only by floating-point noise: their order is decided by z.
    host = cof2_host()
    candidates = enumerate_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.0)),
        product_structure=relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.5)),
        start_fractional=(0.0, 0.25, 0.0),
        end_fractional=(0.0, 0.25, 1.5),
    )
    rank = list(CandidateEvidence)
    keys = [
        (
            cand.below_clearance_floor,
            rank.index(cand.evidence),
            round(float(cand.hop_distance_ang), 4),
            tuple(round(value, 6) for value in cand.fractional_position),
        )
        for cand in candidates
    ]
    assert keys == sorted(keys)


def test_a_candidate_closer_than_the_clearance_floor_ranks_last(cof2_discoveries) -> None:
    # An exchange candidate 0.7 Å from a host atom ranks below an on-hop geometric seed;
    # one 0.9 Å away keeps its place by evidence.
    along_c = cof2_discoveries["along c"].candidates
    exchange = next(c for c in along_c if c.evidence is CandidateEvidence.ENDPOINT_EXCHANGE)
    seed = replace(
        next(c for c in along_c if c.evidence is CandidateEvidence.GEOMETRIC),
        hop_distance_ang=0.0,
    )
    too_close = replace(exchange, clearance_ang=0.7)
    near_but_clear = replace(exchange, clearance_ang=0.9)

    assert eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG == pytest.approx(0.8)
    assert too_close.below_clearance_floor and not near_but_clear.below_clearance_floor
    assert sorted([too_close, seed], key=eb.transition_state_candidate_rank_key) == [
        seed,
        too_close,
    ]
    assert sorted([seed, near_but_clear], key=eb.transition_state_candidate_rank_key) == [
        near_but_clear,
        seed,
    ]


def test_discovery_ranks_every_candidate_under_the_floor_last(cof2_discoveries) -> None:
    for discovery in cof2_discoveries.values():
        below = [
            c.clearance_ang < eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG for c in discovery.candidates
        ]
        assert below == sorted(below)
        assert list(discovery.candidates) == sorted(
            discovery.candidates, key=eb.transition_state_candidate_rank_key
        )


def test_along_110_a_nearer_exchange_candidate_ranks_above_the_off_axis_2b_point(
    cof2_discoveries,
) -> None:
    candidates = cof2_discoveries["along [110]"].candidates
    top = candidates[0]
    assert top.wyckoff_label == "4g"
    assert top.evidence is CandidateEvidence.ENDPOINT_EXCHANGE
    assert top.hop_distance_ang == pytest.approx(0.0, abs=1e-6)
    # The 2b Voronoi point 1.66 Å off this 3.32 Å hop is on an exchange element too:
    # it stays in the main list, below the nearer exchange candidates.
    two_b = next(cand for cand in candidates if cand.wyckoff_label == "2b")
    assert two_b.evidence is CandidateEvidence.ENDPOINT_EXCHANGE
    assert two_b.hop_distance_ang == pytest.approx(1.66, abs=0.01)
    assert not two_b.is_geometric_extra
    nearer = [
        cand
        for cand in candidates
        if cand.evidence is CandidateEvidence.ENDPOINT_EXCHANGE
        and cand.hop_distance_ang < two_b.hop_distance_ang
    ]
    assert nearer and all(candidates.index(c) < candidates.index(two_b) for c in nearer)


def test_only_unconstrained_voronoi_and_wyckoff_seeds_are_geometric_extras(
    cof2_discoveries,
) -> None:
    generic = cof2_discoveries["generic to 4c"]
    assert generic.hop_symmetry is HopSymmetry.IDENTITY_ONLY
    assert generic.hop_operation_count == 0
    assert all(cand.evidence is CandidateEvidence.GEOMETRIC for cand in generic.candidates)
    # The IDPP seed is never an extra; every Voronoi or Wyckoff seed here is.
    assert [cand.source for cand in generic.candidates if not cand.is_geometric_extra] == [
        "idpp_midpoint"
    ]
    assert generic.candidates[0].source == "idpp_midpoint"
    assert generic.candidates[0].hop_distance_ang == pytest.approx(0.0, abs=1e-6)

    along_110 = cof2_discoveries["along [110]"].candidates
    extras = [cand for cand in along_110 if cand.is_geometric_extra]
    assert extras and all(cand.evidence is CandidateEvidence.GEOMETRIC for cand in extras)
    assert all(
        cand.is_geometric_extra
        for cand in along_110
        if cand.evidence is CandidateEvidence.GEOMETRIC and cand.source != "idpp_midpoint"
    )


def test_distance_to_the_hop_is_to_the_finite_unwrapped_segment() -> None:
    lattice = np.diag([4.0, 4.0, 4.0])
    start, end = (0.9, 0.5, 0.5), (1.1, 0.5, 0.5)
    # On the segment, beside it, and past its end (measured to the end, not the line).
    assert distance_to_hop_segment_ang((4.0, 2.0, 2.0), start, end, lattice) == pytest.approx(0.0)
    assert distance_to_hop_segment_ang((4.0, 3.0, 2.0), start, end, lattice) == pytest.approx(1.0)
    assert distance_to_hop_segment_ang((5.4, 2.0, 2.0), start, end, lattice) == pytest.approx(1.0)


def test_undetected_symmetry_still_gives_geometric_seeds(monkeypatch) -> None:
    monkeypatch.setattr(eb, "_path_symmetry_operations", lambda *_args, **_kwargs: None)

    discovery = _discover("along c")

    assert discovery.hop_symmetry is HopSymmetry.UNDETERMINED
    assert discovery.candidates
    assert all(cand.evidence is CandidateEvidence.GEOMETRIC for cand in discovery.candidates)


def test_undetected_symmetry_cannot_map_endpoints_that_are_off_the_hop(monkeypatch) -> None:
    # The relaxed muons sit on (0, 1/4, 0) and (0, 1/4, 1/4); mapping them onto a hop
    # elsewhere in the supercell needs the host's symmetry, so this is a failure.
    monkeypatch.setattr(eb, "_path_symmetry_operations", lambda *_args, **_kwargs: None)
    host = cof2_host()

    with pytest.raises(eb.EnergyBarrierError, match="map the relaxed endpoints"):
        discover_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.0)),
            product_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.5)),
            start_fractional=(0.5, 0.25, 0.0),
            end_fractional=(0.5, 0.25, 0.25),
        )


def test_symmetry_with_no_clear_candidate_says_so(monkeypatch) -> None:
    # With a floor this high, no candidate on a symmetry element is clear of the host.
    monkeypatch.setattr(eb, "TS_CANDIDATE_CLEARANCE_FLOOR_ANG", 10.0)
    discovery = _discover("along c")

    assert discovery.hop_symmetry is HopSymmetry.NONE_CLEAR
    assert discovery.hop_operation_count > 0


def test_an_idpp_seed_that_fell_back_says_so(monkeypatch) -> None:
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("force the linear midpoint")

    monkeypatch.setattr(eb, "_idpp_central_image", _boom)
    host: Structure = host_structure(
        label="Cube", lattice=4.0, species=("Cu",), positions=((0.0, 0.0, 0.0),)
    )
    reactant = relaxed_muon_supercell(host, (1, 1, 1), (0.25, 0.5, 0.5))
    product = relaxed_muon_supercell(host, (1, 1, 1), (0.75, 0.5, 0.5))

    candidates = enumerate_transition_state_candidates(
        pristine_structure=host, reactant_structure=reactant, product_structure=product
    )

    idpp = next(cand for cand in candidates if "idpp_midpoint" in cand.generating_methods)
    assert idpp.idpp_linear_fallback is True
