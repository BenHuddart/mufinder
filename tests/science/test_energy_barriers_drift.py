"""Energy Barriers with relaxed cells whose host lattice drifted rigidly.

A relaxation can leave the whole host translated by a small ``d`` against the
pristine host the symmetry operations come from. Each cell's drift is taken out
before an operation is applied, and positions are given in the frame of the hop's
initial (reactant) cell, so hops, their candidates and their NEB endpoints do not
depend on the drift. The probes are the magnetic rutile CoF2 and the tetragonal
GdRu2Si2 hosts in undisplaced supercells, each cell drifted with
:func:`tests.support.structures.rigidly_drifted`.
"""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science import energy_barriers as eb
from mufinder.science.lattice import nearest_image_delta_matrix
from tests.support.structures import (
    HEXAGONAL_REPEATS,
    HEXAGONAL_THREEFOLD,
    hexagonal_cell_relaxed_everywhere,
    host_operation_image,
    host_structure,
    pushed_from_muon,
    relaxed_muon_supercell,
    rigidly_drifted,
)
from tests.support.symmetry_hosts import (
    gdru2si2_host,
    gdru2si2_relaxed_site,
    magnetic_cof2_host,
)

#: Direction name: (unit direction, the product's drift as a fraction of the reactant's,
#: the drifts in Å it is swept over). Each sweep starts at 0.003 Å, past the 1e-4
#: fractional tolerance (about 0.001 Å), and the two together cover 0.003-0.3 Å.
DIRECTIONS = {
    "along c": ((0.0, 0.0, 1.0), 1.0, (0.003, 0.05, 0.3)),
    "generic": ((0.31, -0.57, 0.76), 0.5, (0.003, 0.01, 0.2)),
}
#: Non-axial differential drift used for downstream Voronoi + IDPP invariance checks.
_DOWNSTREAM_DRIFT_DIRECTION = "generic"
_DOWNSTREAM_DRIFT_MAGNITUDE = 0.2
_GD_Z = 0.0715606
#: Host name: (host factory, supercell repeats, two muon sites in host coordinates).
HOSTS = {
    "CoF2": (
        lambda: magnetic_cof2_host((3.0, -3.0)),
        (2, 2, 2),
        {"a": (0.0, 0.5, 0.0), "b": (0.14, 0.42, 0.08)},
    ),
    "GdRu2Si2": (
        gdru2si2_host,
        (2, 2, 1),
        {"a": (0.0, 0.5, 0.5 + _GD_Z), "b": (0.7904682, 0.2095318, 0.8393515)},
    ),
}
CHARGES = ("positive_muon", "muonium")


def _cells(host_name: str):
    factory, repeats, sites = HOSTS[host_name]
    host = factory()
    return host, {
        key: relaxed_muon_supercell(host, repeats, position, label=key)
        for key, position in sites.items()
    }


def _drift_vector(direction: str, magnitude: float) -> np.ndarray:
    unit, _product, _drifts = DIRECTIONS[direction]
    vector = np.asarray(unit, dtype=float)
    return magnitude * vector / np.linalg.norm(vector)


def _paths(host, reactant, product, charge):
    return eb.enumerate_distinct_muon_paths(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=product,
        charge_state=charge,
    )


def _signature(host, reactant, product, charge):
    """Hop count and lengths, and the first two hops' candidate counts and verdicts."""

    paths = _paths(host, reactant, product, charge)
    hops = []
    for path in paths[:2]:
        discovery = eb.discover_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
            start_fractional=path.start_fractional,
            end_fractional=path.end_fractional,
            charge_state=charge,
        )
        verdicts = Counter(candidate.verdict.value for candidate in discovery.candidates)
        hops.append((len(discovery.candidates), discovery.hop_symmetry, sorted(verdicts.items())))
    return [path.length_ang for path in paths], hops


def _rigid_drift_cases():
    for host, charge, pair in product(HOSTS, CHARGES, (("a", "a"), ("a", "b"))):
        yield pytest.param(host, charge, pair, id=f"{host}-{charge}-{pair[0]}-{pair[1]}")


def _downstream_drift() -> tuple[np.ndarray, float]:
    _unit, product_fraction, _drifts = DIRECTIONS[_DOWNSTREAM_DRIFT_DIRECTION]
    return _drift_vector(_DOWNSTREAM_DRIFT_DIRECTION, _DOWNSTREAM_DRIFT_MAGNITUDE), product_fraction


def _fractional(structure: Structure, vector_ang) -> np.ndarray:
    return np.asarray(vector_ang, dtype=float) @ np.linalg.inv(
        np.asarray(structure.lattice_vectors, dtype=float)
    )


def _same_translation(measured: np.ndarray, expected: np.ndarray) -> bool:
    offset = np.asarray(measured, dtype=float) - np.asarray(expected, dtype=float)
    return bool(np.allclose(offset - np.rint(offset), 0.0, atol=1e-12))


def _ordered_candidates(host, reactant, product, hop_index, translation):
    """One hop's candidates in order: position less ``translation``, verdict and source."""

    path = _paths(host, reactant, product, "positive_muon")[hop_index]
    discovery = eb.discover_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=product,
        start_fractional=path.start_fractional,
        end_fractional=path.end_fractional,
    )
    return [
        (
            np.asarray(candidate.fractional_position) - translation,
            candidate.verdict,
            candidate.source,
        )
        for candidate in discovery.candidates
    ]


def _host_offsets_ang(first, second) -> np.ndarray:
    """How far each host atom of ``second`` is from the same atom of ``first`` (minimum image)."""

    lattice = np.asarray(first.lattice_vectors, dtype=float)
    host = [index for index, label in enumerate(first.species) if label != "H:mu"]
    a = np.asarray(first.fractional_positions, dtype=float)[host]
    b = np.asarray(second.fractional_positions, dtype=float)[host]
    delta = b - a
    delta -= np.rint(delta)
    return np.linalg.norm(delta @ lattice, axis=1)


def _host_sites_offset_ang(first, second) -> float:
    """How far the furthest host atom of ``second`` is from every host atom of ``first``."""

    lattice = np.asarray(first.lattice_vectors, dtype=float)

    def host(structure) -> np.ndarray:
        positions = np.asarray(structure.fractional_positions, dtype=float)
        return positions[[label != "H:mu" for label in structure.species]]

    deltas = nearest_image_delta_matrix(host(second), host(first), lattice)
    return float(np.linalg.norm(deltas @ lattice, axis=-1).min(axis=1).max())


_S, _N, _U = "geometric_seed", "not_a_direct_saddle", "symmetry_undetermined"
_EP, _PL = "exchange_plane", "plane_through_both_sites"
#: Pair: each hop up to 3 Å as (length in Å, candidate count, verdict counts).
_FIXTURE_HOPS = {
    (1, 1): (
        (
            1.3795,
            15,
            {"exchange_axis": 2, "line_through_both_sites": 4, _PL: 8, "zero_force_at_midpoint": 1},
        ),
        (2.9440, 50, {_EP: 14, _S: 8, _N: 28}),
    ),
    (1, 2): (
        (1.7176, 12, {_S: 4, _N: 8}),
        (2.6845, 99, {_S: 22, _N: 76, _U: 1}),
        (2.9733, 108, {_S: 11, _N: 89, _U: 8}),
    ),
    (2, 2): (
        (1.7477, 23, {_EP: 6, _S: 4, _N: 13}),
        (1.7832, 10, {_N: 4, _PL: 5, "zero_force_at_midpoint": 1}),
        (2.4157, 22, {_EP: 4, _S: 2, _N: 16}),
        (2.4717, 29, {_EP: 8, _N: 15, _PL: 6}),
        (2.7206, 94, {_S: 7, _N: 86, _U: 1}),
        (2.9816, 51, {_S: 8, _N: 39, _U: 4}),
    ),
}
_FIXTURE_HOPS[(2, 1)] = _FIXTURE_HOPS[(1, 2)]


class TestRigidDriftInvariance:
    def test_cell_host_drift_recovers_every_direction_and_magnitude(self) -> None:
        """Check the full 2 x 3 (direction, magnitude) drift matrix directly on ``cell_host_drift``."""

        gd_host = gdru2si2_host()
        probes: list[tuple[str, Structure, Structure]] = [
            (
                f"GdRu2Si2-relaxed-site-{site}",
                gd_host,
                gdru2si2_relaxed_site(site, parent_structure_id=gd_host.id),
            )
            for site in (1, 2)
        ]
        for host_name in HOSTS:
            host, cells = _cells(host_name)
            probes.append((f"{host_name}-undisplaced", host, cells["a"]))
            probes.append((f"{host_name}-pushed", host, pushed_from_muon(cells["a"])))

        for label, host, cell in probes:
            base_drift = eb.cell_host_drift(host, cell)
            for direction, (_unit, product_fraction, magnitudes) in DIRECTIONS.items():
                for magnitude in magnitudes:
                    drift = _drift_vector(direction, magnitude)
                    for scale in dict.fromkeys((1.0, product_fraction)):
                        shifted = rigidly_drifted(cell, scale * drift)
                        assert _same_translation(
                            eb.cell_host_drift(host, shifted) - base_drift,
                            _fractional(shifted, scale * drift),
                        ), (label, direction, magnitude, scale)

    @pytest.mark.slow
    @pytest.mark.parametrize("host_name,charge,pair", _rigid_drift_cases())
    def test_hops_and_their_candidates_do_not_depend_on_a_rigid_drift(
        self, host_name, charge, pair
    ) -> None:
        host, cells = _cells(host_name)
        first, second = pair
        lengths, hops = _signature(host, cells[first], cells[second], charge)
        assert lengths

        drift, product_fraction = _downstream_drift()
        drifted_lengths, drifted_hops = _signature(
            host,
            rigidly_drifted(cells[first], drift),
            rigidly_drifted(cells[second], product_fraction * drift),
            charge,
        )
        assert drifted_lengths == pytest.approx(lengths, abs=1e-6)
        assert drifted_hops == hops

    def test_a_cell_drift_follows_a_rigid_translation_past_one_displaced_ion(self) -> None:
        host, cells = _cells("GdRu2Si2")
        cell = cells["a"]
        positions = [list(row) for row in cell.fractional_positions]
        positions[0][0] += 0.03
        distorted = Structure(
            label="a",
            lattice_vectors=cell.lattice_vectors,
            species=list(cell.species),
            fractional_positions=positions,
            parent_structure_id=cell.parent_structure_id,
            properties=dict(cell.properties),
        )
        translation = np.array([0.01, 0.0, 0.0]) @ np.asarray(cell.lattice_vectors, dtype=float)
        translated = rigidly_drifted(distorted, translation)

        assert _same_translation(
            eb.cell_host_drift(host, translated) - eb.cell_host_drift(host, distorted),
            _fractional(cell, translation),
        )
        lengths = [path.length_ang for path in _paths(host, distorted, distorted, "positive_muon")]
        assert lengths[0] == pytest.approx(1.3754, abs=1e-4)
        assert [
            path.length_ang for path in _paths(host, translated, translated, "positive_muon")
        ] == pytest.approx(lengths, abs=1e-9)

    def test_cell_drift_survives_eviction_from_a_full_cache(self, monkeypatch) -> None:
        # Exercise eviction even when the test workers each see very few structures.
        monkeypatch.setattr(eb, "_CELL_DRIFT_CACHE", {})
        monkeypatch.setattr(eb, "_CELL_DRIFT_CACHE_SIZE", 1)
        host, cells = _cells("CoF2")
        cell = cells["a"]
        shifted = rigidly_drifted(cell, (0.01, 0.02, 0.03))

        original = eb.cell_host_drift(host, cell)
        assert not _same_translation(eb.cell_host_drift(host, shifted), original)
        assert len(eb._CELL_DRIFT_CACHE) == 1
        assert eb.cell_host_drift(host, cell) == pytest.approx(original)

    def test_a_cell_whose_host_cannot_be_paired_has_no_drift(self) -> None:
        host, cells = _cells("GdRu2Si2")
        other = host_structure(label="other")
        unpaired = relaxed_muon_supercell(other, (1, 1, 1), (0.1, 0.2, 0.3))

        assert eb.cell_host_drift(host, unpaired) == pytest.approx([0.0, 0.0, 0.0])

    def test_a_drift_that_cannot_be_found_raises_an_energy_barrier_error(self, monkeypatch) -> None:
        import mufinder.science.muon_distortion as muon_distortion

        host, cells = _cells("GdRu2Si2")
        cell = rigidly_drifted(pushed_from_muon(cells["a"]), (0.01, 0.02, 0.0))
        monkeypatch.setattr(muon_distortion, "_GEOMETRIC_MEDIAN_MAX_ITERATIONS", 0)
        monkeypatch.setattr(eb, "_CELL_DRIFT_CACHE", {})

        with pytest.raises(eb.EnergyBarrierError, match="did not converge"):
            eb.cell_host_drift(host, cell)


class TestTetragonalRigidTranslation:
    @pytest.mark.parametrize("pair", ((1, 1), (1, 2), (2, 2)))
    def test_hops_between_the_relaxed_tetragonal_cells_do_not_depend_on_a_rigid_translation(
        self,
        pair,
    ) -> None:
        host = gdru2si2_host()
        cells = {site: gdru2si2_relaxed_site(site, parent_structure_id=host.id) for site in (1, 2)}
        first, second = pair
        lengths, hops = _signature(host, cells[first], cells[second], "positive_muon")
        assert lengths

        drift, product_fraction = _downstream_drift()
        drifted_lengths, drifted_hops = _signature(
            host,
            rigidly_drifted(cells[first], drift),
            rigidly_drifted(cells[second], product_fraction * drift),
            "positive_muon",
        )
        assert drifted_lengths == pytest.approx(lengths, abs=1e-6)
        assert drifted_hops == hops

    @pytest.mark.parametrize("hop_index", (0, 1, 2))
    def test_the_candidate_order_does_not_depend_on_a_rigid_translation(self, hop_index) -> None:
        host = gdru2si2_host()
        cell = gdru2si2_relaxed_site(2, parent_structure_id=host.id)
        lattice = np.asarray(cell.lattice_vectors, dtype=float)
        ordered = _ordered_candidates(host, cell, cell, hop_index, np.zeros(3))

        drift, product_fraction = _downstream_drift()
        drifted = _ordered_candidates(
            host,
            rigidly_drifted(cell, drift),
            rigidly_drifted(cell, product_fraction * drift),
            hop_index,
            _fractional(cell, drift),
        )
        assert [row[1:] for row in drifted] == [row[1:] for row in ordered]
        offsets = np.asarray([row[0] for row in drifted]) - np.asarray([row[0] for row in ordered])
        offsets -= np.rint(offsets)
        # The IDPP midpoint and clearance optimisers converge to about 1e-4 Å.
        assert np.abs(offsets @ lattice).max() < 1e-3


class TestSelfSiteAndFrameDrift:
    @pytest.mark.parametrize("magnitude", (0.003, 0.05, 0.3))
    def test_a_hop_is_given_in_the_frame_of_its_initial_cell(self, magnitude) -> None:
        host, cells = _cells("CoF2")
        drift = _drift_vector("generic", magnitude)
        reactant = rigidly_drifted(cells["a"], drift)
        product = rigidly_drifted(cells["b"], 0.5 * drift)
        lattice = np.asarray(reactant.lattice_vectors, dtype=float)
        shift = drift @ np.linalg.inv(lattice)

        undrifted = _paths(host, cells["a"], cells["b"], "positive_muon")
        drifted = _paths(host, reactant, product, "positive_muon")

        for before, after in zip(undrifted, drifted, strict=True):
            for start_or_end in ("start_fractional", "end_fractional"):
                moved = np.asarray(getattr(before, start_or_end)) + shift
                offset = nearest_image_delta_matrix(
                    [moved], [getattr(after, start_or_end)], lattice
                )
                assert np.linalg.norm(offset[0, 0] @ lattice) == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.slow
    @pytest.mark.parametrize("charge", CHARGES)
    def test_a_hop_between_images_of_one_site_matches_its_own_site_at_both_ends(
        self, charge
    ) -> None:
        host, cells = _cells("CoF2")
        drift = _drift_vector("generic", 0.05)
        site = rigidly_drifted(cells["a"], drift)
        catalogue = [("a", site)]

        paths = _paths(host, site, site, charge)
        assert paths
        # One hop of each length (muonium has seven, of four lengths): each costs a discovery.
        lengths: set[float] = set()
        for path in paths:
            if round(path.length_ang, 3) in lengths:
                continue
            lengths.add(round(path.length_ang, 3))
            discovery = eb.discover_transition_state_candidates(
                pristine_structure=host,
                reactant_structure=site,
                product_structure=site,
                start_fractional=path.start_fractional,
                end_fractional=path.end_fractional,
                charge_state=charge,
            )
            start_matches, end_matches = eb.catalogue_site_matches(
                pristine_structure=host,
                cell_structure=site,
                positions=[path.start_fractional, path.end_fractional],
                catalogue=catalogue,
                operations=discovery.operations,
            )
            muon = np.asarray(site.fractional_positions[-1], dtype=float)
            lattice = np.asarray(site.lattice_vectors, dtype=float)
            for position, matches in (
                (path.start_fractional, start_matches),
                (path.end_fractional, end_matches),
            ):
                (match,) = matches
                assert match.key == "a"
                assert match.distance_ang == pytest.approx(0.0, abs=1e-6)
                # The site's own relaxed muon is not a copy of it; any other image is.
                offset = nearest_image_delta_matrix([muon], [position], lattice)[0, 0] @ lattice
                assert match.symmetry_copy is bool(np.linalg.norm(offset) > 1e-6)

            candidates = eb.catalogue_site_candidates(
                discovery, pristine_structure=host, cell_structure=site, catalogue=catalogue
            )
            ends = [
                np.asarray(end, dtype=float) @ lattice
                for end in eb.unwrapped_hop_endpoints(
                    path.start_fractional, path.end_fractional, lattice
                )
            ]
            for candidate in candidates:
                if "catalogue_site" not in candidate.generating_methods:
                    continue
                here = np.asarray(candidate.cartesian_position_ang, dtype=float)
                assert min(np.linalg.norm(here - end) for end in ends) > 0.1

    @pytest.mark.parametrize("host_name", tuple(HOSTS))
    def test_neb_endpoints_of_a_drifted_pair_share_one_host_frame(self, host_name) -> None:
        host, cells = _cells(host_name)
        drift = _drift_vector("generic", 0.2)
        reactant = rigidly_drifted(cells["a"], drift)
        product = rigidly_drifted(cells["a"], 0.5 * drift)
        paths = _paths(host, reactant, product, "positive_muon")
        assert paths

        for path in paths[:3]:
            prepared = eb.prepare_transition_state_structures(
                pristine_structure=host,
                reactant_structure=reactant,
                product_structure=product,
                reactant_anchor_fractional=path.start_fractional,
                product_anchor_fractional=path.end_fractional,
            )
            # An undisplaced host: both endpoints' hosts are the reactant's, atom for atom.
            assert _host_offsets_ang(prepared.reactant, prepared.product).max() <= 1e-6
            # ... and the reactant's host stays where the relaxation left it.
            assert _host_sites_offset_ang(reactant, prepared.reactant) <= 1e-6

    def test_a_relaxed_saddle_seed_is_put_in_the_endpoints_host_frame(self) -> None:
        host, cells = _cells("GdRu2Si2")
        drift = _drift_vector("generic", 0.2)
        reactant = rigidly_drifted(cells["a"], drift)
        product = rigidly_drifted(cells["a"], 0.5 * drift)
        (path, *_rest) = _paths(host, reactant, product, "positive_muon")
        prepared = eb.prepare_transition_state_structures(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
            reactant_anchor_fractional=path.start_fractional,
            product_anchor_fractional=path.end_fractional,
        )
        lattice = np.asarray(reactant.lattice_vectors, dtype=float)
        start, end = eb.unwrapped_hop_endpoints(path.start_fractional, path.end_fractional, lattice)
        shift = drift @ np.linalg.inv(lattice)
        # The saddle relaxed in its own cell, drifted another way, at the hop's midpoint.
        _factory, repeats, _sites = HOSTS["GdRu2Si2"]
        midpoint_host = np.mod(0.5 * (start + end) - shift, 1.0) * np.asarray(repeats)
        saddle = rigidly_drifted(
            relaxed_muon_supercell(host, repeats, midpoint_host, label="saddle"),
            _drift_vector("along c", 0.1),
        )

        intermediate = eb.seeded_intermediate_structure(
            prepared.reactant,
            prepared.product,
            relaxed_ts_structure=saddle,
            pristine_structure=host,
            start_fractional=path.start_fractional,
            end_fractional=path.end_fractional,
        )

        assert _host_offsets_ang(prepared.reactant, intermediate).max() <= 1e-6
        muon = np.asarray(intermediate.fractional_positions[-1], dtype=float)
        offset = nearest_image_delta_matrix([0.5 * (start + end)], [muon], lattice)[0, 0] @ lattice
        assert np.linalg.norm(offset) <= 1e-6

    def test_the_nearest_symmetry_image_is_given_in_the_target_cells_frame(self) -> None:
        host, cells = _cells("CoF2")
        drift = _drift_vector("generic", 0.2)
        cell = rigidly_drifted(cells["a"], drift)
        lattice = np.asarray(cell.lattice_vectors, dtype=float)
        shift = drift @ np.linalg.inv(lattice)
        seed = np.asarray(cells["b"].fractional_positions[-1], dtype=float)
        # An image of the seed under an operation of the pristine host, in the drifted frame.
        target = np.mod(np.array([-seed[0], -seed[1], -seed[2]]) + shift, 1.0)

        position, _rotation = eb.nearest_symmetry_image(host, cell, seed, target)

        offset = nearest_image_delta_matrix([target], [position], lattice)[0, 0] @ lattice
        assert np.linalg.norm(offset) <= 1e-6

    def test_the_representative_hop_does_not_depend_on_round_off(self) -> None:
        host, cells = _cells("CoF2")
        reference = _paths(host, cells["a"], cells["a"], "muonium")
        lattice = np.asarray(cells["a"].lattice_vectors, dtype=float)

        rng = np.random.default_rng(7)
        for _trial in range(8):
            noisy = rigidly_drifted(cells["a"], rng.normal(scale=1e-12, size=3))
            paths = _paths(host, noisy, noisy, "muonium")
            assert len(paths) == len(reference)
            for before, after in zip(reference, paths, strict=True):
                assert after.length_ang == pytest.approx(before.length_ang, abs=1e-9)
                for name in ("start_fractional", "end_fractional"):
                    offset = nearest_image_delta_matrix(
                        [getattr(before, name)], [getattr(after, name)], lattice
                    )[0, 0]
                    assert np.linalg.norm(offset @ lattice) <= 1e-6

    def test_discovery_puts_the_product_in_the_reactants_frame_by_default(self) -> None:
        host, cells = _cells("CoF2")
        drift = _drift_vector("generic", 0.2)

        def discover(reactant, product):
            return eb.discover_transition_state_candidates(
                pristine_structure=host, reactant_structure=reactant, product_structure=product
            )

        undrifted = discover(cells["a"], cells["b"])
        drifted = discover(
            rigidly_drifted(cells["a"], drift), rigidly_drifted(cells["b"], 0.5 * drift)
        )

        assert len(drifted.candidates) == len(undrifted.candidates)
        assert [c.verdict for c in drifted.candidates] == [c.verdict for c in undrifted.candidates]

    def test_a_product_moved_across_a_cell_face_keeps_the_shortest_hop(self) -> None:
        host = host_structure(label="host")
        lattice = np.asarray(host.lattice_vectors, dtype=float)
        # In the pristine frame the hop is x = 0.05 → -0.01. Only the reactant's cell
        # drifted (+0.06 in x), so the product's muon moves from 0.99 to 0.05 in its frame.
        reactant = rigidly_drifted(
            relaxed_muon_supercell(host, (1, 1, 1), (0.05, 0.25, 0.25)),
            np.array([0.06, 0, 0]) @ lattice,
        )
        product = relaxed_muon_supercell(host, (1, 1, 1), (0.99, 0.25, 0.25))

        discovery = eb.discover_transition_state_candidates(
            pristine_structure=host, reactant_structure=reactant, product_structure=product
        )

        assert discovery.candidates
        assert discovery.candidates[0].path_length_ang == pytest.approx(0.06 * 5.0, abs=1e-6)

    def test_a_product_given_as_an_explicit_image_keeps_that_image(self) -> None:
        host = host_structure(label="host")
        lattice = np.asarray(host.lattice_vectors, dtype=float)
        # In the pristine frame the hop is x = 0.07 → 1.01, the image written out. The
        # reactant's cell drifted -0.05 in x, so in its frame the hop is 0.02 → 0.96,
        # not the short way round to -0.04.
        reactant = rigidly_drifted(
            relaxed_muon_supercell(host, (1, 1, 1), (0.07, 0.25, 0.25)),
            np.array([-0.05, 0, 0]) @ lattice,
        )
        product = relaxed_muon_supercell(host, (1, 1, 1), (0.5, 0.25, 0.25))
        product.fractional_positions[-1] = [1.01, 0.25, 0.25]

        discovery = eb.discover_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
            corridor_radius_ang=0.5,
        )

        (midpoint,) = [
            candidate for candidate in discovery.candidates if candidate.source == "idpp_midpoint"
        ]
        assert midpoint.unwrapped_fractional_position[0] == pytest.approx(0.49, abs=0.05)

    def test_a_hop_at_the_cutoff_stays_whichever_way_the_cells_drifted(self) -> None:
        host = host_structure(label="host")
        lattice = np.asarray(host.lattice_vectors, dtype=float)
        reactant = relaxed_muon_supercell(host, (1, 1, 1), (0.1, 0.25, 0.25))
        product = relaxed_muon_supercell(host, (1, 1, 1), (0.4, 0.25, 0.25))
        length = float(np.linalg.norm(np.array([0.3, 0.0, 0.0]) @ lattice))

        def lengths(reactant_drift, product_drift):
            return [
                path.length_ang
                for path in eb.enumerate_distinct_muon_paths(
                    pristine_structure=host,
                    reactant_structure=rigidly_drifted(reactant, np.array([reactant_drift, 0, 0])),
                    product_structure=rigidly_drifted(product, np.array([product_drift, 0, 0])),
                    max_distance_ang=length,
                )
            ]

        undrifted = lengths(0.0, 0.0)
        assert undrifted[-1] == pytest.approx(length, abs=1e-12)
        for drifts in ((0.001, -0.001), (-0.001, 0.001), (0.0013, -0.0007)):
            assert lengths(*drifts) == pytest.approx(undrifted, abs=1e-9), drifts

    @pytest.mark.parametrize("face", (0.0, 1.0, 1.0 + 1e-12))
    def test_a_product_on_a_cell_face_gives_the_same_hop_however_the_face_is_written(
        self, face
    ) -> None:
        host = host_structure(label="host")
        lattice = np.asarray(host.lattice_vectors, dtype=float)
        reactant = rigidly_drifted(
            relaxed_muon_supercell(host, (1, 1, 1), (0.05, 0.25, 0.25)),
            np.array([0.06, 0, 0]) @ lattice,
        )
        product = relaxed_muon_supercell(host, (1, 1, 1), (0.5, 0.25, 0.25))
        product.fractional_positions[-1] = [face, 0.25, 0.25]

        discovery = eb.discover_transition_state_candidates(
            pristine_structure=host, reactant_structure=reactant, product_structure=product
        )

        assert discovery.candidates
        assert discovery.candidates[0].path_length_ang == pytest.approx(0.05 * 5.0, abs=1e-6)

    def test_a_relaxed_saddle_seed_across_a_cell_face_lands_between_the_endpoints(self) -> None:
        host = host_structure(label="host")
        lattice = np.asarray(host.lattice_vectors, dtype=float)
        drift = np.array([0.06, 0.0, 0.0]) @ lattice
        # In the pristine frame the endpoints are at x = -0.05 and 0.03 and the saddle at
        # -0.01; the endpoints' cells drifted by +0.06 in x, so they sit at 0.01 and 0.09.
        reactant = rigidly_drifted(
            relaxed_muon_supercell(host, (1, 1, 1), (0.95, 0.25, 0.25)), drift
        )
        product = rigidly_drifted(
            relaxed_muon_supercell(host, (1, 1, 1), (0.03, 0.25, 0.25)), drift
        )
        saddle = relaxed_muon_supercell(host, (1, 1, 1), (0.99, 0.25, 0.25), label="saddle")

        intermediate = eb.seeded_intermediate_structure(
            reactant, product, relaxed_ts_structure=saddle, pristine_structure=host
        )

        assert intermediate.fractional_positions[-1] == pytest.approx([0.05, 0.25, 0.25], abs=1e-9)

    def test_a_product_that_is_a_turned_copy_of_the_reactant_gives_the_reactants_hops(self) -> None:
        # Every ion moved, and the product cell is the reactant's exact threefold image.
        host, cell = hexagonal_cell_relaxed_everywhere()
        turned = host_operation_image(cell, HEXAGONAL_REPEATS, HEXAGONAL_THREEFOLD, (0.0, 0.0, 0.0))

        def lengths(product):
            return [
                path.length_ang
                for path in eb.enumerate_distinct_muon_paths(
                    pristine_structure=host,
                    reactant_structure=cell,
                    product_structure=product,
                    max_distance_ang=0.8,
                )
            ]

        own = lengths(cell)
        across = lengths(turned)

        assert len(own) == 4
        assert across == pytest.approx(own, abs=1e-6)


class TestTetragonalDriftVerdicts:
    @pytest.mark.slow
    @pytest.mark.parametrize("pair", tuple(_FIXTURE_HOPS))
    def test_the_relaxed_tetragonal_cells_give_their_hops_and_verdicts(self, pair) -> None:
        # Some Voronoi seeds lie 0.005-0.02 Å from a mirror that fixes only one end of
        # their hop; whether they snap onto it (0.01 Å) or read as undetermined (0.02 Å)
        # is a threshold outcome that the drift convention can move by a few thousandths.
        host = gdru2si2_host()
        cells = {site: gdru2si2_relaxed_site(site, parent_structure_id=host.id) for site in (1, 2)}
        reactant, product = (cells[site] for site in pair)
        paths = eb.enumerate_distinct_muon_paths(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
            max_distance_ang=3.0,
        )

        found = []
        for path in paths:
            discovery = eb.discover_transition_state_candidates(
                pristine_structure=host,
                reactant_structure=reactant,
                product_structure=product,
                start_fractional=path.start_fractional,
                end_fractional=path.end_fractional,
            )
            verdicts = Counter(candidate.verdict.value for candidate in discovery.candidates)
            found.append((path.length_ang, len(discovery.candidates), dict(verdicts)))

        expected = _FIXTURE_HOPS[pair]
        assert [hop[0] for hop in found] == pytest.approx([hop[0] for hop in expected], abs=1e-3)
        assert [hop[1:] for hop in found] == [hop[1:] for hop in expected]
