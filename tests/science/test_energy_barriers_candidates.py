"""Site-symmetry verdicts, provenance and order of transition-state candidates.

The probes are rutile CoF2 (P4_2/mnm, a = 4.695 Å, c = 3.18 Å, u = 0.303) and the
GdRu2Si2 worked example (I4/mmm) in undisplaced supercells, with hop endpoints in
supercell-fractional coordinates.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science import energy_barriers as eb
from mufinder.science.energy_barriers import (
    HopSymmetry,
    TransitionStateCandidate,
    discover_transition_state_candidates,
    distance_to_hop_segment_ang,
    enumerate_transition_state_candidates,
)
from mufinder.science.site_symmetry import Exclusion, OperationKind, SiteJudgement, SiteVerdict
from tests.support.structures import host_structure, relaxed_muon_supercell
from tests.support.symmetry_hosts import cof2_host, gdru2si2_host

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
    monkeypatch.setattr(eb, "_hop_symmetry", lambda *_args, **_kwargs: None)

    # It fails before any seed is generated or endpoint aligned.
    def _no_generation(*_args, **_kwargs):
        raise AssertionError("discovery went on after symmetry detection failed")

    monkeypatch.setattr(eb, "_single_muon_position", _no_generation)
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


def test_the_along_c_midpoint_has_zero_force_and_keeps_every_method(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along c"]
    top = discovery.candidates[0]

    assert top.wyckoff_label == "4d"
    assert top.fractional_position == pytest.approx((0.0, 0.25, 0.125))
    assert top.verdict is SiteVerdict.ZERO_FORCE_AT_MIDPOINT
    assert top.site.free_force_components == 0
    assert top.site.through_both_dimension == 1
    assert top.generating_methods == (
        "symmetry_locus",
        "wyckoff",
        "voronoi_aperture",
        "idpp_midpoint",
    )
    assert top.source == "symmetry_locus"
    assert top.idpp_linear_fallback is False
    assert discovery.hop_symmetry is HopSymmetry.CONSTRAINED


def test_an_exchange_operation_on_the_hop_is_a_swap_in_the_site_group(cof2_discoveries) -> None:
    # The saved exchange flag and the site group's pair action agree at every candidate,
    # and a swap always zeroes the force along the straight hop.
    for discovery in cof2_discoveries.values():
        for cand in discovery.candidates:
            assert cand.site.swaps_endpoints is cand.exchanges_endpoints
            if cand.exchanges_endpoints:
                assert cand.site.along_hop_force_zero


def _assert_ranked(candidates) -> None:
    keys = [
        (
            cand.clearance_ang < eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG,
            cand.on_endpoint,
            list(SiteVerdict).index(cand.verdict),
            round(float(cand.hop_distance_ang), 4),
            tuple(round(value, 6) for value in cand.fractional_position),
        )
        for cand in candidates
    ]
    assert keys == sorted(keys)


def test_candidates_are_ordered_by_clearance_verdict_then_distance(cof2_discoveries) -> None:
    for discovery in cof2_discoveries.values():
        _assert_ranked(discovery.candidates)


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
    _assert_ranked(candidates)


def test_a_candidate_closer_than_the_clearance_floor_ranks_last(cof2_discoveries) -> None:
    # The zero-force midpoint 0.7 Å from a host atom ranks below an on-hop geometric
    # seed; 0.9 Å away it keeps its place by verdict.
    along_c = cof2_discoveries["along c"].candidates
    midpoint = along_c[0]
    seed = replace(
        next(c for c in along_c if c.verdict is SiteVerdict.GEOMETRIC_SEED),
        hop_distance_ang=0.0,
    )
    too_close = replace(midpoint, clearance_ang=0.7)
    near_but_clear = replace(midpoint, clearance_ang=0.9)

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


def test_a_seed_on_an_endpoint_ranks_last_even_when_its_symmetry_is_unknown(
    cof2_discoveries,
) -> None:
    candidates = list(cof2_discoveries["along c"].candidates)
    unknown = SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED)
    clear = [replace(cand, site=unknown) for cand in candidates[1:]]
    on_site = replace(
        candidates[0], site=unknown, hop_distance_ang=0.0, coincides_with_endpoint=True
    )

    ranked = sorted([on_site, *clear], key=eb.transition_state_candidate_rank_key)

    assert on_site.on_endpoint
    assert ranked[-1] is on_site


def test_a_candidate_on_an_endpoint_ranks_last_among_the_clear_ones(cof2_discoveries) -> None:
    candidates = cof2_discoveries["along [110]"].candidates
    seed = next(c for c in candidates if c.verdict is SiteVerdict.GEOMETRIC_SEED)
    excluded = next(c for c in candidates if c.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE)
    on_site = replace(
        seed,
        hop_distance_ang=0.0,
        site=replace(
            seed.site, verdict=SiteVerdict.NOT_A_DIRECT_SADDLE, exclusion=Exclusion.ON_INITIAL_SITE
        ),
    )

    assert on_site.on_endpoint and not on_site.below_clearance_floor
    ranked = sorted([on_site, excluded, seed], key=eb.transition_state_candidate_rank_key)
    assert ranked[-1] is on_site


def test_discovery_ranks_every_candidate_under_the_floor_last(cof2_discoveries) -> None:
    for discovery in cof2_discoveries.values():
        below = [
            c.clearance_ang < eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG for c in discovery.candidates
        ]
        assert below == sorted(below)
        assert list(discovery.candidates) == sorted(
            discovery.candidates, key=eb.transition_state_candidate_rank_key
        )


def test_along_110_the_off_hop_2b_point_is_not_a_direct_saddle(cof2_discoveries) -> None:
    candidates = cof2_discoveries["along [110]"].candidates
    top = candidates[0]
    assert top.wyckoff_label == "4g"
    assert top.verdict is SiteVerdict.EXCHANGE_AXIS
    assert top.hop_distance_ang == pytest.approx(0.0, abs=1e-6)
    # The 2b point 1.66 Å off this hop is on an exchange element too, but its
    # inversion sends the sites to another pair: it ranks after every clear candidate
    # with another verdict and stays in the main list, with its zero force reported.
    two_b = next(cand for cand in candidates if cand.wyckoff_label == "2b")
    assert two_b.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert two_b.site.exclusion is Exclusion.PAIR_MOVED
    assert two_b.site.moving_operation == (OperationKind.INVERSION, 1)
    assert two_b.site.free_force_components == 0
    assert two_b.site.swaps_endpoints
    assert not two_b.is_geometric_extra
    others = [
        cand
        for cand in candidates
        if not cand.below_clearance_floor and cand.verdict is not SiteVerdict.NOT_A_DIRECT_SADDLE
    ]
    assert all(candidates.index(c) < candidates.index(two_b) for c in others)


def test_only_identity_voronoi_and_wyckoff_seeds_are_geometric_extras(cof2_discoveries) -> None:
    generic = cof2_discoveries["generic to 4c"]
    # Special points off this generic hop all move the pair: excluded rows do not make a
    # constrained hop, whatever their force, so the hop is mixed and has no line.
    assert generic.hop_symmetry is HopSymmetry.MIXED
    assert any(
        cand.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE and cand.site.along_hop_force_zero
        for cand in generic.candidates
    )
    assert generic.hop_operation_count == 0
    assert generic.candidates[0].source == "idpp_midpoint"
    assert generic.candidates[0].verdict is SiteVerdict.GEOMETRIC_SEED
    assert generic.candidates[0].hop_distance_ang == pytest.approx(0.0, abs=1e-6)
    for cand in generic.candidates:
        methods = set(cand.generating_methods)
        assert cand.is_geometric_extra is (
            cand.verdict is SiteVerdict.GEOMETRIC_SEED
            and methods <= {"wyckoff", "voronoi_aperture"}
        )
    # A Wyckoff seed whose site symmetry moves the pair stays in the main list.
    assert any(
        cand.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE and not cand.is_geometric_extra
        for cand in generic.candidates
    )


def test_the_site_judge_follows_a_moved_position(cof2_discoveries) -> None:
    candidates = cof2_discoveries["along [110]"].candidates
    top = candidates[0]
    two_b = next(cand for cand in candidates if cand.wyckoff_label == "2b")
    general = next(cand for cand in candidates if cand.verdict is SiteVerdict.GEOMETRIC_SEED)

    at_2b = top.site_judge.judge(two_b.unwrapped_fractional_position)
    at_general = top.site_judge.judge(general.unwrapped_fractional_position)
    at_top = top.site_judge.judge(top.unwrapped_fractional_position)

    assert at_2b.site == two_b.site and at_2b.wyckoff_label == "2b"
    assert at_general.site.verdict is SiteVerdict.GEOMETRIC_SEED
    assert at_general.wyckoff_label == general.wyckoff_label
    assert at_top.site == top.site and at_top.wyckoff_label == "4g"
    assert at_2b.labelled

    # Without the label the verdict is the same and the result says the label is owed.
    unlabelled = replace(top.site_judge, _wyckoff_cache={}).judge(
        two_b.unwrapped_fractional_position, label=False
    )
    assert unlabelled.site == at_2b.site
    assert not unlabelled.labelled and unlabelled.wyckoff_label == ""


def test_distance_to_the_hop_is_to_the_finite_unwrapped_segment() -> None:
    lattice = np.diag([4.0, 4.0, 4.0])
    start, end = (0.9, 0.5, 0.5), (1.1, 0.5, 0.5)
    # On the segment, beside it, and past its end (measured to the end, not the line).
    assert distance_to_hop_segment_ang((4.0, 2.0, 2.0), start, end, lattice) == pytest.approx(0.0)
    assert distance_to_hop_segment_ang((4.0, 3.0, 2.0), start, end, lattice) == pytest.approx(1.0)
    assert distance_to_hop_segment_ang((5.4, 2.0, 2.0), start, end, lattice) == pytest.approx(1.0)


def test_undetected_symmetry_leaves_every_candidate_undetermined(monkeypatch) -> None:
    # Detection failure never falls back to the identity: no candidate is called a
    # geometric seed, and none moves out of sight under Details for being one.
    monkeypatch.setattr(eb, "_hop_symmetry", lambda *_args, **_kwargs: None)

    discovery = _discover("along c")

    assert discovery.hop_symmetry is HopSymmetry.UNDETERMINED
    assert discovery.candidates
    assert all(cand.verdict is SiteVerdict.SYMMETRY_UNDETERMINED for cand in discovery.candidates)
    judged = discovery.candidates[0].site_judge.judge((0.1, 0.2, 0.3))
    assert judged.site.verdict is SiteVerdict.SYMMETRY_UNDETERMINED
    # Nothing is claimed for the position: no Wyckoff label, no order, no exchange.
    assert judged.wyckoff_label == "" and judged.site_symmetry_symbol is None
    assert judged.stabilizer_order is None and judged.exchanges_endpoints is None


def test_distinct_special_points_with_the_same_operations_keep_their_own_labels() -> None:
    # In a simple cubic host 1a and 1b are fixed by the same 48 operations; a judge that
    # named one first must still name the other by its own Wyckoff position.
    from ase import Atoms

    host = host_structure(lattice=4.0, species=("Si",), positions=((0.0, 0.0, 0.0),))
    atoms = Atoms("Si", scaled_positions=[(0.0, 0.0, 0.0)], cell=np.diag([4.0] * 3), pbc=True)
    rotations, translations = eb._hop_symmetry(atoms, symprec=1e-3, charge_state=None).operations
    judge = eb.CandidateSiteJudge(
        rotations=np.asarray(rotations, dtype=float),
        translations=np.asarray(translations, dtype=float),
        lattice=np.diag([4.0, 4.0, 4.0]),
        start_fractional=np.array([0.25, 0.5, 0.5]),
        end_fractional=np.array([0.75, 0.5, 0.5]),
        determined=True,
        tolerance_ang=0.01,
        coincidence_tolerance_ang=0.05,
        pristine_structure=host,
        supercell_matrix=np.eye(3),
        symprec=1e-3,
        occupancy_tolerance_ang=0.05,
    )

    def fresh(point):
        return replace(judge, _wyckoff_cache={}).judge(point)

    first, second = judge.judge((0.0, 0.0, 0.0)), judge.judge((0.5, 0.5, 0.5))
    assert first.site.operation_count == second.site.operation_count == 48
    assert first.wyckoff_label == fresh((0.0, 0.0, 0.0)).wyckoff_label
    assert second.wyckoff_label == fresh((0.5, 0.5, 0.5)).wyckoff_label == "1b"


def test_a_label_is_the_host_s_whatever_the_supercell_operations_are() -> None:
    # In a 2x1x1 supercell two positions can both be fixed by the identity alone while
    # the host gives them different Wyckoff positions; each keeps its own label.
    from ase import Atoms

    host = host_structure(lattice=4.0, species=("Si",), positions=((0.0, 0.0, 0.0),))
    supercell = Atoms(
        "Si2",
        scaled_positions=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
        cell=np.diag([8.0, 4.0, 4.0]),
        pbc=True,
    )
    rotations, translations = eb._hop_symmetry(
        supercell, symprec=1e-3, charge_state=None
    ).operations
    judge = eb.CandidateSiteJudge(
        rotations=np.asarray(rotations, dtype=float),
        translations=np.asarray(translations, dtype=float),
        lattice=np.diag([8.0, 4.0, 4.0]),
        start_fractional=np.array([0.05, 0.5, 0.5]),
        end_fractional=np.array([0.45, 0.5, 0.5]),
        determined=True,
        tolerance_ang=0.01,
        coincidence_tolerance_ang=0.05,
        pristine_structure=host,
        supercell_matrix=np.diag([2.0, 1.0, 1.0]),
        symprec=1e-3,
        occupancy_tolerance_ang=0.05,
    )
    first = judge.judge((0.1, 0.31, 0.41))
    second = judge.judge((0.1, 0.2, 0.41))

    assert first.site.operation_count == second.site.operation_count == 1
    for position, judged in (((0.1, 0.31, 0.41), first), ((0.1, 0.2, 0.41), second)):
        assert (
            judged.wyckoff_label == replace(judge, _wyckoff_cache={}).judge(position).wyckoff_label
        )
    assert first.wyckoff_label != second.wyckoff_label


def test_endpoint_coincidence_does_not_follow_the_occupancy_setting() -> None:
    # A looser host-occupancy tolerance must not turn the along-c midpoint, 0.8 Å from
    # each site, into a candidate on a site.
    discovery = _discover("along c", occupancy_tolerance_ang=0.85)

    midpoint = next(cand for cand in discovery.candidates if cand.wyckoff_label == "4d")
    assert midpoint.verdict is SiteVerdict.ZERO_FORCE_AT_MIDPOINT
    assert not midpoint.on_endpoint


def test_undetected_symmetry_cannot_map_endpoints_that_are_off_the_hop(monkeypatch) -> None:
    # The relaxed muons sit on (0, 1/4, 0) and (0, 1/4, 1/4); mapping them onto a hop
    # elsewhere in the supercell needs the host's symmetry, so this is a failure.
    monkeypatch.setattr(eb, "_hop_symmetry", lambda *_args, **_kwargs: None)
    host = cof2_host()

    with pytest.raises(eb.EnergyBarrierError, match="map the relaxed endpoints"):
        discover_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.0)),
            product_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.5)),
            start_fractional=(0.5, 0.25, 0.0),
            end_fractional=(0.5, 0.25, 0.25),
        )


#: The GdRu2Si2 worked example's hops in its 2×2×1 supercell: (start, end) supercell-
#: fractional, and the two muon sites in host-fractional coordinates. Site 1 is 8g,
#: site 2 a 16m position.
_SITE_1_Z = 0.0715606
GDRU2SI2_HOPS = {
    "site 1 along c": (
        (0.0, 0.75, 0.5 + _SITE_1_Z),
        (0.0, 0.75, 0.5 - _SITE_1_Z),
        (0.0, 0.5, 0.5 + _SITE_1_Z),
        (0.0, 0.5, 0.5 - _SITE_1_Z),
    ),
    "site 1 along [1 -1 0]": (
        (0.25, 0.0, _SITE_1_Z),
        (0.0, 0.25, _SITE_1_Z),
        (0.5, 0.0, _SITE_1_Z),
        (0.0, 0.5, _SITE_1_Z),
    ),
    "site 1 to site 2": (
        (0.75, 0.0, 1.0 - _SITE_1_Z),
        (0.8952341, 0.1047659, 0.8393515),
        (0.5, 0.0, 1.0 - _SITE_1_Z),
        (0.7904682, 0.2095318, 0.8393515),
    ),
}


@pytest.fixture(scope="module")
def gdru2si2_discoveries() -> dict[str, eb.TransitionStateDiscovery]:
    host = gdru2si2_host()
    found = {}
    for name, (start, end, host_start, host_end) in GDRU2SI2_HOPS.items():
        found[name] = discover_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=relaxed_muon_supercell(host, (2, 2, 1), host_start),
            product_structure=relaxed_muon_supercell(host, (2, 2, 1), host_end),
            start_fractional=start,
            end_fractional=end,
        )
    return found


def test_gdru2si2_along_c_has_its_4c_midpoint_first(gdru2si2_discoveries) -> None:
    discovery = gdru2si2_discoveries["site 1 along c"]
    top = discovery.candidates[0]

    assert top.wyckoff_label == "4c"
    assert top.verdict is SiteVerdict.ZERO_FORCE_AT_MIDPOINT
    assert discovery.hop_symmetry is HopSymmetry.CONSTRAINED
    _assert_ranked(discovery.candidates)


def test_gdru2si2_across_the_diagonal_mirror(gdru2si2_discoveries) -> None:
    candidates = gdru2si2_discoveries["site 1 along [1 -1 0]"].candidates
    top = candidates[0]
    # The 16m points on the diagonal mirror between the sites exchange them.
    assert top.wyckoff_label == "16m"
    assert top.verdict is SiteVerdict.EXCHANGE_PLANE
    assert top.site.free_force_components == 2
    assert top.hop_distance_ang == pytest.approx(0.0, abs=1e-6)
    # The 8h point beside the hop has a twofold that moves the pair.
    eight_h = next(cand for cand in candidates if cand.wyckoff_label == "8h")
    assert eight_h.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert eight_h.site.exclusion is Exclusion.PAIR_MOVED
    # The 4e point on the fourfold axis is under the floor and not a direct saddle.
    four_e = next(cand for cand in candidates if cand.wyckoff_label == "4e")
    assert four_e.site_symmetry_symbol == "4mm"
    assert four_e.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    assert four_e.below_clearance_floor and candidates[-1] is four_e
    _assert_ranked(candidates)


def test_gdru2si2_site_1_to_site_2_has_no_exchange(gdru2si2_discoveries) -> None:
    discovery = gdru2si2_discoveries["site 1 to site 2"]

    assert discovery.hop_symmetry is HopSymmetry.MIXED
    assert not any(cand.site.swaps_endpoints for cand in discovery.candidates)
    assert discovery.candidates[0].source == "idpp_midpoint"
    assert discovery.candidates[0].verdict is SiteVerdict.GEOMETRIC_SEED
    assert {cand.verdict for cand in discovery.candidates} == {
        SiteVerdict.GEOMETRIC_SEED,
        SiteVerdict.NOT_A_DIRECT_SADDLE,
    }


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


def _cof2_catalogue(**sites: tuple[float, float, float]) -> list[tuple[str, Structure]]:
    host = cof2_host()
    return [
        (key, relaxed_muon_supercell(host, COF2_SUPERCELL, position))
        for key, position in sites.items()
    ]


def _matches(discovery: eb.TransitionStateDiscovery, catalogue) -> list[tuple[str, ...]]:
    host = cof2_host()
    return eb.catalogue_site_matches(
        pristine_structure=host,
        cell_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.0)),
        positions=[cand.fractional_position for cand in discovery.candidates],
        catalogue=catalogue,
        operations=discovery.operations,
    )


def test_a_catalogued_site_at_a_candidate_is_matched_with_its_distance(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along c"]
    matches = _matches(discovery, _cof2_catalogue(four_d=(0.0, 0.5, 0.25), two_b=(0.5, 0.5, 0.0)))

    # The 4d midpoint of the hop along c is the catalogued 4d site, at its own position.
    (midpoint_matches,) = [row for row in matches if row]
    index = matches.index(midpoint_matches)
    assert discovery.candidates[index].wyckoff_label == "4d"
    assert discovery.candidates[index].verdict is SiteVerdict.ZERO_FORCE_AT_MIDPOINT
    (match,) = midpoint_matches
    assert match.key == "four_d"
    assert match.distance_ang == pytest.approx(0.0, abs=1e-6)
    assert not match.symmetry_copy


def test_a_symmetry_copy_of_a_catalogued_site_is_matched_as_a_copy(cof2_discoveries) -> None:
    discovery = cof2_discoveries["generic to 4c"]
    # Another 4d site of the cell: the candidate at the hop's 4d point is its image.
    matches = _matches(discovery, _cof2_catalogue(four_d=(0.5, 0.0, 0.25)))

    matched = [(discovery.candidates[i], row) for i, row in enumerate(matches) if row]
    assert [cand.wyckoff_label for cand, _row in matched] == ["4d"]
    ((cand, (match,)),) = matched
    assert match.symmetry_copy
    assert match.distance_ang <= eb.SITE_IMAGE_MATCH_TOLERANCE_ANG
    # A match keeps a Voronoi or Wyckoff seed in the main list.
    extra = next(c for c in discovery.candidates if c.is_geometric_extra)
    assert not replace(extra, catalogue_matches=(match,)).is_geometric_extra


def test_a_site_beyond_the_tolerance_or_in_another_cell_is_not_matched(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along c"]
    host = cof2_host()
    # 0.2 Å off the 4d point along c: further than the 0.1 Å tolerance.
    shift = 0.2 / host.lattice_vectors[2][2]
    beyond = _cof2_catalogue(off=(0.0, 0.5, 0.25 + shift))
    other_cell = [("other", relaxed_muon_supercell(host, (2, 2, 1), (0.0, 0.5, 0.25)))]

    assert not any(_matches(discovery, beyond))
    assert not any(_matches(discovery, other_cell))


def test_a_match_at_the_sites_own_position_gives_that_distance() -> None:
    host = cof2_host()
    site = relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.25))
    a = 2 * host.lattice_vectors[0][0]
    muon = np.array(site.fractional_positions[-1], dtype=float)
    # The own position is 0.09 Å away; a copy (here a small translation) 0.01 Å away.
    point = muon + np.array([0.09 / a, 0.0, 0.0])
    operations = (
        np.stack([np.eye(3), np.eye(3)]),
        np.array([[0.0, 0.0, 0.0], [0.08 / a, 0.0, 0.0]]),
    )

    ((match,),) = eb.catalogue_site_matches(
        pristine_structure=host,
        cell_structure=site,
        positions=[point],
        catalogue=[("site", site)],
        operations=operations,
    )

    assert not match.symmetry_copy
    assert match.distance_ang == pytest.approx(0.09, abs=1e-6)


def test_a_drifted_cell_is_compared_in_its_own_frame(cof2_discoveries) -> None:
    host = cof2_host()
    discovery = cof2_discoveries["along c"]
    reactant = relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.0))
    # The hop's cells drifted rigidly by 0.2 Å along a; its candidates moved with them.
    shift = np.array([0.2 / (2 * host.lattice_vectors[0][0]), 0.0, 0.0])
    drifted = replace(
        reactant,
        fractional_positions=[list(np.asarray(p) + shift) for p in reactant.fractional_positions],
    )
    positions = [np.asarray(c.fractional_position) + shift for c in discovery.candidates]

    matches = eb.catalogue_site_matches(
        pristine_structure=host,
        cell_structure=drifted,
        positions=positions,
        catalogue=_cof2_catalogue(four_d=(0.0, 0.5, 0.25)),
        operations=discovery.operations,
    )

    (row,) = [row for row in matches if row]
    assert row[0].distance_ang == pytest.approx(0.0, abs=1e-6)


def _with_catalogue(discovery: eb.TransitionStateDiscovery, catalogue):
    host = cof2_host()
    return eb.catalogue_site_candidates(
        discovery,
        pristine_structure=host,
        cell_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.0)),
        catalogue=catalogue,
    )


def _catalogue_found(candidates) -> list[eb.TransitionStateCandidate]:
    return [c for c in candidates if "catalogue_site" in c.generating_methods]


def test_a_catalogued_site_on_an_exchange_plane_is_a_candidate(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along [110]"]
    # On the mirror that swaps the [110] hop's ends, 0.35 Å from the nearest sampled
    # candidate; the hop's operations give a second copy of it at -z.
    candidates = _with_catalogue(discovery, _cof2_catalogue(plane=(0.3, 0.7, 0.12)))

    found = _catalogue_found(candidates)
    assert len(candidates) == len(discovery.candidates) + 2
    assert sorted(tuple(np.round(c.unwrapped_fractional_position, 6)) for c in found) == [
        (0.15, 0.35, -0.06),
        (0.15, 0.35, 0.06),
    ]
    for candidate in found:
        assert candidate.source == "catalogue_site"
        assert candidate.generating_methods == ("catalogue_site",)
        assert candidate.verdict is SiteVerdict.EXCHANGE_PLANE
        assert candidate.wyckoff_label == "8j"
        assert candidate.site_judge is not None
        assert not candidate.is_geometric_extra
    # Placed among the others by the usual order, not ranked apart.
    assert list(candidates) == sorted(candidates, key=eb.transition_state_candidate_rank_key)


def test_a_catalogued_site_off_every_swap_element_is_not_added(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along [110]"]
    # 0.38 Å off the exchange mirror.
    off = _cof2_catalogue(off=(0.30, 0.66, 0.12))

    assert _with_catalogue(discovery, off) == discovery.candidates


def test_a_catalogued_site_at_a_sampled_candidate_merges_into_it(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along [110]"]
    aperture = next(c for c in discovery.candidates if c.verdict is SiteVerdict.EXCHANGE_PLANE)
    # 0.05 Å from the Voronoi aperture on the exchange mirror, along the mirror's c.
    shift = 0.05 / (2 * cof2_host().lattice_vectors[2][2])
    site = 2 * np.asarray(aperture.fractional_position) + np.array([0.0, 0.0, 2 * shift])

    candidates = _with_catalogue(discovery, _cof2_catalogue(near=tuple(site)))

    assert len(candidates) == len(discovery.candidates)
    merged = [c for c in candidates if c.source == "voronoi_aperture" and _catalogue_found([c])]
    assert merged
    for candidate in merged:
        assert candidate.generating_methods == ("voronoi_aperture", "catalogue_site")
        # The sampled position is kept.
        assert any(
            c.fractional_position == candidate.fractional_position for c in discovery.candidates
        )


def test_the_hops_own_sites_are_not_added(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along [110]"]
    ends = _cof2_catalogue(start=(0.0, 0.5, 0.0), end=(0.5, 1.0, 0.0))

    assert _with_catalogue(discovery, ends) == discovery.candidates


def test_only_catalogued_sites_inside_the_search_corridor_are_added() -> None:
    narrow = _discover("along [110]", corridor_radius_ang=0.4)

    # 0.51 Å from the hop: outside a 0.4 Å corridor.
    assert _with_catalogue(narrow, _cof2_catalogue(plane=(0.3, 0.7, 0.12))) == narrow.candidates
    # 0.18 Å from the hop: inside it.
    inside = _catalogue_found(_with_catalogue(narrow, _cof2_catalogue(plane=(0.27, 0.73, 0.04))))
    assert [round(c.hop_distance_ang, 3) for c in inside] == [0.184, 0.184]


def test_catalogued_site_copies_come_from_the_hops_own_operations(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along [110]"]
    # With the identity alone, only the site's own position is a copy.
    identity = (np.eye(3).reshape(1, 3, 3), np.zeros((1, 3)))
    alone = replace(discovery, operations=identity)

    found = _catalogue_found(_with_catalogue(alone, _cof2_catalogue(plane=(0.3, 0.7, 0.12))))

    assert [tuple(np.round(c.unwrapped_fractional_position, 6)) for c in found] == [
        (0.15, 0.35, 0.06)
    ]


def test_a_catalogued_site_on_a_hop_across_the_cell_boundary_is_judged_unwrapped() -> None:
    host = cof2_host()
    # The [110] hop the other way, from x = 0 to x = -1/4: its midpoint is across the
    # supercell's boundary, as is the catalogued site on its exchange mirror.
    discovery = discover_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (0.0, 0.5, 0.0)),
        product_structure=relaxed_muon_supercell(host, COF2_SUPERCELL, (1.5, 0.0, 0.0)),
        start_fractional=(0.0, 0.25, 0.0),
        end_fractional=(0.75, 0.0, 0.0),
    )

    found = _catalogue_found(_with_catalogue(discovery, _cof2_catalogue(plane=(-0.3, 0.3, -0.12))))

    assert sorted(tuple(np.round(c.unwrapped_fractional_position, 6)) for c in found) == [
        (-0.15, 0.15, -0.06),
        (-0.15, 0.15, 0.06),
    ]
    assert {c.verdict for c in found} == {SiteVerdict.EXCHANGE_PLANE}
    assert all(c.hop_distance_ang == pytest.approx(0.506, abs=1e-3) for c in found)


def test_without_the_hops_symmetry_no_catalogued_site_is_added(cof2_discoveries) -> None:
    discovery = replace(cof2_discoveries["along [110]"], builder=None)

    assert (
        _with_catalogue(discovery, _cof2_catalogue(plane=(0.3, 0.7, 0.12))) == discovery.candidates
    )


def test_the_hop_symmetry_follows_the_listed_candidates(cof2_discoveries) -> None:
    discovery = cof2_discoveries["along [110]"]
    plane = next(c for c in discovery.candidates if c.verdict is SiteVerdict.EXCHANGE_PLANE)
    seeds = [c for c in discovery.candidates if c.verdict is SiteVerdict.GEOMETRIC_SEED]

    catalogued = replace(plane, source="catalogue_site", generating_methods=("catalogue_site",))
    mixed = replace(discovery, candidates=tuple(seeds), hop_symmetry=HopSymmetry.MIXED)

    # Discovery's summary stands until a catalogued site adds a candidate.
    assert eb.listed_hop_symmetry(mixed, seeds) is HopSymmetry.MIXED
    # A catalogued site on the exchange plane is a constraint the list shows.
    assert eb.listed_hop_symmetry(mixed, [*seeds, catalogued]) is HopSymmetry.CONSTRAINED
    undetermined = replace(discovery, hop_symmetry=HopSymmetry.UNDETERMINED)
    assert eb.listed_hop_symmetry(undetermined, [catalogued]) is HopSymmetry.UNDETERMINED
