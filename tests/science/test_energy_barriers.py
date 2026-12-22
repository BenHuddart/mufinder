from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from mufinder.castep_io.ts_parser import TransitionStateImage, parse_transition_state_file
from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import Structure
from mufinder.science import energy_barriers as eb
from mufinder.science.energy_barriers import (
    EnergyBarrierError,
    HopProfile,
    LocusEvaluation,
    TransitionStateCandidate,
    _linear_midpoint_atoms,
    _muon_host_clearance,
    _structure_to_atoms,
    clip_plane_to_cell_mesh,
    enumerate_distinct_muon_paths,
    enumerate_transition_state_candidates,
    evaluate_locus_position,
    hop_clearance_profile,
    hop_uep_profile,
    idpp_intermediate_structure,
    imaginary_mode_tangent_angle_deg,
    neb_farm_distribution,
    nudge_along_transverse_imaginary_mode,
    prepare_transition_state_structures,
    seeded_intermediate_structure,
    snap_locus_to_max_clearance,
    snap_locus_to_uep_optimum,
    transverse_imaginary_nudge_direction,
    uep_registered,
)
from mufinder.science.lattice import nearest_image_distance, nearest_image_distance_matrix
from mufinder.science.quantum_phonons import structure_from_phonon_calculation
from mufinder.science.site_symmetry import SiteVerdict
from mufinder.science.spglib_compat import (
    spglib_cell,
    species_to_atomic_numbers,
    symmetry_operations,
)
from mufinder.science.uep import (
    classify_hessian_eigenvalues,
    classify_stationary_point,
    classify_stationary_point_from_frequencies,
)
from mufinder.science.wyckoff_analysis import SymmetryLocus, project_to_symmetry_locus
from tests.support.structures import (
    BODY_CENTRE,
    host_structure,
    relaxed_muon_supercell,
    si_pair_host,
)
from tests.support.symmetry_hosts import (
    cof2_host,
    gdru2si2_host,
    gdru2si2_phonon,
    gdru2si2_relaxed_site,
    hcp_host,
    magnetic_cof2_host,
)
from tests.support.uep_sources import si2_uep_field


def _relaxed_structure(label: str, muon_fractional: list[float]) -> Structure:
    return Structure(
        label=label,
        origin="muon_relaxation",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.98, 0.0, 0.0], [0.52, 0.5, 0.5], muon_fractional],
        properties={"atomic_spins": [1.0, -1.0, 0.0]},
    )


def _overlapping_midpoint_endpoints() -> tuple[Structure, Structure]:
    # A host Cu sits just off the straight muon path so the *linear* midpoint lands almost on
    # top of it (~0.2 A) -- the exact pathology that blew up the Oct->Oct NEB (191 eV/A initial
    # force). Placing the Cu off-axis gives IDPP a well-defined perpendicular escape direction.
    lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]

    def endpoint(label: str, muon: list[float]) -> Structure:
        return Structure(
            label=label,
            origin="muon_relaxation",
            lattice_vectors=lattice,
            species=["Cu", "H:mu"],
            fractional_positions=[[0.5, 0.30, 0.25], muon],
            properties={"atomic_spins": [0.0, 0.0]},
        )

    # Avoid an exactly-half-cell hop (0.25->0.75): a 0.5 displacement is min-image ambiguous and
    # wraps the muon the other way round the cell. A 0.30->0.70 hop puts the linear midpoint at
    # x=0.5, right next to the Cu at x=0.5.
    return endpoint("siteA", [0.30, 0.25, 0.25]), endpoint("siteB", [0.70, 0.25, 0.25])


# --- Path symmetry: full pair orbits and collinear magnetic order ---------------

COF2_4C = (0.0, 0.5, 0.0)


COF2_SUPERCELL = (2, 2, 2)


HCP_SUPERCELL = (2, 2, 2)


PAIR_ORBIT_CUTOFF_ANG = 4.0


def _paths(host: Structure, repeats: Any, start: Any, end: Any) -> list[float]:
    paths = enumerate_distinct_muon_paths(
        pristine_structure=host,
        reactant_structure=relaxed_muon_supercell(host, repeats, start),
        product_structure=relaxed_muon_supercell(host, repeats, end),
        max_distance_ang=PAIR_ORBIT_CUTOFF_ANG,
    )
    return [round(path.length_ang, 3) for path in paths]


def _cof2_paths(host: Structure, start: Any, end: Any) -> list[float]:
    return _paths(host, COF2_SUPERCELL, start, end)


def _periodic(delta: np.ndarray) -> np.ndarray:
    return delta - np.rint(delta)


def _brute_force_path_lengths(
    host: Structure, start: Any, end: Any, repeats: Any = COF2_SUPERCELL
) -> list[float]:
    """Union every (start, end) pair with its images under every crystal operation.

    Written apart from the code under test: one class per pair orbit, with a hop
    and its reverse in one class when both ends lie on one orbit. Each pair is
    the hop to the end's nearest image.
    """

    supercell = relaxed_muon_supercell(host, repeats, start)
    lattice = np.asarray(supercell.lattice_vectors, dtype=float)
    positions = np.asarray(supercell.fractional_positions[:-1], dtype=float)
    numbers = species_to_atomic_numbers(supercell.species[:-1])
    operations = symmetry_operations((lattice, positions, numbers), symprec=1e-3)
    assert operations is not None
    rotations, translations = operations
    counts = np.asarray(repeats, dtype=float)

    def orbit(position: Any) -> np.ndarray:
        scaled = np.asarray(position, dtype=float) / counts
        images = np.mod(rotations @ scaled + translations, 1.0)
        keys = np.mod(np.rint(images * 1e6).astype(np.int64), 1_000_000)
        _keys, first = np.unique(keys, axis=0, return_index=True)
        return images[np.sort(first)]

    def index_in(members: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Index in ``members`` of each position, periodically (-1 if none)."""

        close = np.all(np.abs(_periodic(positions[..., None, :] - members)) < 1e-6, axis=-1)
        return np.where(close.any(axis=-1), close.argmax(axis=-1), -1)

    def images_in(members: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Index in ``members`` of each operation's image of each position (-1 if none)."""

        images = np.einsum("oij,pj->opi", rotations, positions) + translations[:, None, :]
        return index_in(members, images)

    starts, ends = orbit(start), orbit(end)
    start_images, end_images = images_in(starts, starts), images_in(ends, ends)
    same = bool(np.all(index_in(ends, starts) >= 0))
    distances = nearest_image_distance_matrix(starts, ends, lattice)
    first, last = np.nonzero((distances > 1e-4) & (distances <= PAIR_ORBIT_CUTOFF_ANG))
    pair = np.full(distances.shape, -1)
    pair[first, last] = np.arange(len(first))
    # Every operation joins each pair to its image pair (and, for one orbit, to
    # the reversed image); the classes are the connected components.
    image_pairs = [pair[start_images[:, first], end_images[:, last]]]
    if same:
        end_as_start, start_as_end = index_in(starts, ends), index_in(ends, starts)
        image_pairs.append(
            pair[end_as_start[end_images[:, last]], start_as_end[start_images[:, first]]]
        )
    sources = np.concatenate(
        [np.broadcast_to(np.arange(len(first)), image.shape).ravel() for image in image_pairs]
    )
    targets = np.concatenate([image.ravel() for image in image_pairs])
    linked = targets >= 0
    graph = coo_matrix(
        (np.ones(int(linked.sum())), (sources[linked], targets[linked])),
        shape=(len(first), len(first)),
    )
    _count, labels = connected_components(graph, directed=False)
    lengths: dict[int, float] = {}
    for label, i, j in zip(labels, first, last):
        lengths.setdefault(int(label), float(distances[i, j]))
    return sorted(round(length, 3) for length in lengths.values())


def _generic_sites() -> list[tuple[float, float, float]]:
    rng = np.random.default_rng(1)
    return [(float(x), float(y), float(z)) for x, y, z in rng.random((6, 3))]


def _simple_cubic_iron(**properties: Any) -> Structure:
    return Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        properties=properties,
    )


def _cube_centre_hops(host: Structure) -> list[np.ndarray]:
    reactant = relaxed_muon_supercell(host, (4, 4, 4), (0.5, 0.5, 0.5))
    paths = enumerate_distinct_muon_paths(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=reactant,
        max_distance_ang=3.1,
    )
    return [_periodic(np.subtract(path.end_fractional, path.start_fractional)) for path in paths]


def _cof2_4c_hop(host: Structure, length_ang: float) -> Any:
    reactant = relaxed_muon_supercell(host, COF2_SUPERCELL, COF2_4C)
    paths = enumerate_distinct_muon_paths(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=reactant,
        max_distance_ang=PAIR_ORBIT_CUTOFF_ANG,
    )
    return next(path for path in paths if round(path.length_ang, 2) == length_ang)


_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


_CUBIC_CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


def _band_image(
    positions: tuple[tuple[float, float, float], ...],
    *,
    species: tuple[str, ...] | None = None,
    cell: tuple[tuple[float, float, float], ...] = _CUBIC_CELL,
) -> TransitionStateImage:
    return TransitionStateImage(
        label="TST",
        iteration=1,
        reaction_coordinate=0.0,
        energy=0.0,
        lattice_vectors=cell,
        species=species or tuple("H" for _ in positions),
        cartesian_positions=positions,
        forces=tuple((0.0, 0.0, 0.0) for _ in positions),
    )


# --- The rotation from a site's phonon calculation onto another image of the site ----


def _phonon_site(number: int) -> Structure:
    return structure_from_phonon_calculation(gdru2si2_phonon(number))


def _relaxed_muon(number: int) -> np.ndarray:
    cell = gdru2si2_relaxed_site(number)
    muon = list(cell.species).index("H:mu")
    return np.asarray(cell.fractional_positions[muon]) @ np.asarray(cell.lattice_vectors)


class TestEnergyBarriersPathEnumerationAndBandDistances:
    def test_enumerate_distinct_muon_paths_returns_ordered_paths(self) -> None:
        pristine = si_pair_host(label="host", positions=BODY_CENTRE)
        reactant = _relaxed_structure("siteA", [0.25, 0.25, 0.25])
        product = _relaxed_structure("siteB", [0.75, 0.25, 0.25])

        paths = enumerate_distinct_muon_paths(
            pristine_structure=pristine,
            reactant_structure=reactant,
            product_structure=product,
        )

        assert paths
        assert all(path.length_ang > 0.0 for path in paths)
        assert paths[0].start_fractional == (0.25, 0.25, 0.25)

    def test_prepare_transition_state_structures_aligns_product_to_path(self) -> None:
        pristine = si_pair_host(label="host", positions=BODY_CENTRE)
        reactant = _relaxed_structure("siteA", [0.25, 0.25, 0.25])
        product = _relaxed_structure("siteB", [0.75, 0.25, 0.25])

        prepared = prepare_transition_state_structures(
            pristine_structure=pristine,
            reactant_structure=reactant,
            product_structure=product,
            reactant_anchor_fractional=(0.25, 0.25, 0.25),
            product_anchor_fractional=(0.75, 0.25, 0.25),
        )

        assert prepared.reactant.species == reactant.species
        assert prepared.product.species == product.species
        assert prepared.product.fractional_positions[-1] == [0.75, 0.25, 0.25]
        assert prepared.reactant.properties["atomic_spins"] == [1.0, -1.0, 0.0]

    def test_enumerate_distinct_muon_paths_respects_max_distance(self) -> None:
        pristine = si_pair_host(label="host", positions=BODY_CENTRE)
        reactant = _relaxed_structure("siteA", [0.25, 0.25, 0.25])
        product = _relaxed_structure("siteB", [0.75, 0.25, 0.25])

        paths = enumerate_distinct_muon_paths(
            pristine_structure=pristine,
            reactant_structure=reactant,
            product_structure=product,
            max_distance_ang=1.9,
        )

        assert paths == ()

    def test_idpp_intermediate_bows_muon_off_host_atom(self) -> None:
        reactant, product = _overlapping_midpoint_endpoints()

        linear_clearance = _muon_host_clearance(
            _linear_midpoint_atoms(
                _structure_to_atoms(reactant, require_muon=True),
                _structure_to_atoms(product, require_muon=True),
            )
        )
        assert linear_clearance < 0.3  # linear midpoint overlaps the host

        intermediate = idpp_intermediate_structure(reactant, product)

        # Structure integrity: same atoms, same order, muon preserved as a tagged species.
        assert intermediate.species == reactant.species
        assert len(intermediate.fractional_positions) == len(reactant.fractional_positions)

        idpp_clearance = _muon_host_clearance(_structure_to_atoms(intermediate, require_muon=True))
        # IDPP must pull the muon well clear of the host (target Cu-mu distance is ~1 A here),
        # and by contract it never returns something worse than the linear midpoint.
        assert idpp_clearance > 0.8
        assert idpp_clearance >= linear_clearance

    def test_idpp_intermediate_preserves_clean_short_hop(self) -> None:
        # When the linear midpoint is already clear, the result must still be a valid single-muon
        # intermediate that is no worse than linear (the acceptance gate's contract).
        lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]

        def endpoint(label: str, muon: list[float]) -> Structure:
            return Structure(
                label=label,
                origin="muon_relaxation",
                lattice_vectors=lattice,
                species=["Cu", "Cu", "H:mu"],
                fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], muon],
                properties={"atomic_spins": [0.0, 0.0, 0.0]},
            )

        reactant = endpoint("siteA", [0.20, 0.50, 0.50])
        product = endpoint("siteB", [0.30, 0.50, 0.50])

        intermediate = idpp_intermediate_structure(reactant, product)
        assert intermediate.species == reactant.species
        assert _muon_host_clearance(_structure_to_atoms(intermediate, require_muon=True)) > 0.0

    def test_idpp_intermediate_warns_and_falls_back_when_optimiser_fails(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A silent fall-back would reintroduce the muon-on-host overlap IDPP exists to prevent, so the
        # failure path must log a warning and still return the linear midpoint (job generation unblocked).
        reactant, product = _overlapping_midpoint_endpoints()

        def _boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("optimiser diverged")

        monkeypatch.setattr(eb, "_idpp_central_image", _boom)

        with caplog.at_level(logging.WARNING, logger="mufinder.science.energy_barriers"):
            intermediate = idpp_intermediate_structure(reactant, product)

        assert any(
            "falling back to the linear midpoint" in record.message for record in caplog.records
        )

        # Result equals the linear midpoint (muon clearance matches, structure still valid).
        linear = _linear_midpoint_atoms(
            _structure_to_atoms(reactant, require_muon=True),
            _structure_to_atoms(product, require_muon=True),
        )
        result_clearance = _muon_host_clearance(
            _structure_to_atoms(intermediate, require_muon=True)
        )
        assert result_clearance == pytest.approx(_muon_host_clearance(linear))

    def test_neb_farm_distribution_estimates_an_even_split(self) -> None:
        distribution = neb_farm_distribution(images=11, farms=3)

        assert distribution.steady_counts == (4, 4, 3)
        # The first sweep estimate includes the two endpoints: 13 images over 3 farms.
        assert distribution.first_sweep_counts == (5, 4, 4)
        assert distribution.efficiency == pytest.approx(11 / 12)
        assert distribution.idle_farms == 0

    def test_neb_farm_distribution_flags_poor_pairings(self) -> None:
        # The busiest farm in the model has 3 images, giving 15 slots for 11 images.
        assert neb_farm_distribution(images=11, farms=5).efficiency == pytest.approx(11 / 15)
        # Even splits are perfect regardless of size.
        assert neb_farm_distribution(images=12, farms=4).efficiency == pytest.approx(1.0)
        assert neb_farm_distribution(images=11, farms=1).steady_counts == (11,)

    def test_neb_farm_distribution_reports_idle_farms(self) -> None:
        distribution = neb_farm_distribution(images=3, farms=5)

        assert distribution.steady_counts == (1, 1, 1, 0, 0)
        assert distribution.idle_farms == 2

    @pytest.mark.parametrize("site", [COF2_4C, *_generic_sites()[:4]])
    def test_same_site_paths_match_brute_force_pair_orbits(
        self, site: tuple[float, float, float]
    ) -> None:
        # Keying hops by their rotated hop vector merged hops that no single operation
        # relates (4c: 4 paths for 5 classes; generic sites lost up to 5 each).
        host = magnetic_cof2_host(None)

        assert _cof2_paths(host, site, site) == _brute_force_path_lengths(host, site, site)

    @pytest.mark.parametrize(
        ("start", "end"),
        [((0.0, 0.0, 0.5), (0.0, 0.0, 0.5)), _generic_sites()[0:2], (_generic_sites()[2],) * 2],
    )
    def test_hexagonal_paths_match_brute_force_pair_orbits(self, start: Any, end: Any) -> None:
        # In a 120-degree cell the fractional fold is not the nearest image, so hops
        # are measured to the nearest image; one hop must not come back as several.
        host = hcp_host()

        assert _paths(host, HCP_SUPERCELL, start, end) == _brute_force_path_lengths(
            host, start, end, HCP_SUPERCELL
        )

    def test_cross_site_paths_match_brute_force_pair_orbits(self) -> None:
        host = magnetic_cof2_host(None)
        start, end = _generic_sites()[4:]

        assert _cof2_paths(host, start, end) == _brute_force_path_lengths(host, start, end)

    def test_cof2_4c_hops_of_equal_length_past_different_fluorines_are_two_paths(self) -> None:
        # From one 4c site the +-[110] and +-[1-10] hops are both 3.32 A long, but one
        # passes 1.63 A from the nearest F at its midpoint and the other 0.37 A.
        host = magnetic_cof2_host(None)

        assert _cof2_paths(host, COF2_4C, COF2_4C) == [1.59, 3.18, 3.32, 3.32, 3.681]

    @pytest.mark.parametrize(
        "spins",
        # Spins read from calculated populations differ slightly between sublattices.
        [[3.0, -3.0], [2.971, -2.968]],
    )
    def test_two_sublattice_antiferromagnet_keeps_the_crystal_paths(
        self, spins: list[float]
    ) -> None:
        # Every CoF2 operation keeps the spin pattern or flips it as a whole, and a
        # global flip leaves a collinear calculation's energy unchanged.
        plain = magnetic_cof2_host(None)
        antiferromagnet = magnetic_cof2_host(spins)
        reactant = relaxed_muon_supercell(antiferromagnet, COF2_SUPERCELL, COF2_4C)

        assert _cof2_paths(antiferromagnet, COF2_4C, COF2_4C) == _cof2_paths(
            plain, COF2_4C, COF2_4C
        )
        assert not eb.hop_symmetry_operations(antiferromagnet, reactant).lowers_crystal_symmetry

    def test_stripe_order_splits_a_hop_the_non_magnetic_host_merges(self) -> None:
        # Spins alternate along a and repeat along b and c. The fourfold axes that
        # turn a into b map the stripes onto neither themselves nor their flip, so the
        # cube-centre hop along a and the one across the stripes are distinct.
        plain = _simple_cubic_iron()
        stripe = _simple_cubic_iron(atomic_spins=[2.0], propagation_vector=[0.5, 0.0, 0.0])

        assert len(_cube_centre_hops(plain)) == 1
        hops = _cube_centre_hops(stripe)
        assert len(hops) == 2
        assert sum(abs(hop[0]) > 0.1 for hop in hops) == 1
        assert eb.hop_symmetry_operations(
            stripe, relaxed_muon_supercell(stripe, (4, 4, 4), (0.5, 0.5, 0.5))
        ).lowers_crystal_symmetry
        assert not eb.hop_symmetry_operations(
            plain, relaxed_muon_supercell(plain, (4, 4, 4), (0.5, 0.5, 0.5))
        ).lowers_crystal_symmetry

    def test_non_collinear_moments_fall_back_to_the_crystal_symmetry(self) -> None:
        stripe = _simple_cubic_iron(
            atomic_spins=[2.0],
            propagation_vector=[0.5, 0.0, 0.0],
            magnetic_structure={
                "moments": [{"vector": [1.0, 0.0, 0.0]}, {"vector": [0.0, 1.0, 0.0]}]
            },
        )

        assert len(_cube_centre_hops(stripe)) == 1

    def test_ferrimagnet_paths_cover_only_the_magnetic_orbit_of_the_start(self) -> None:
        # Unequal Co moments: the operations that swap the two Co sublattices map the
        # spins onto neither pattern, so the 4c sites beside each Co are distinct and
        # the hops to the other kind (1.59 A along c) are not paths from this site.
        ferrimagnet = magnetic_cof2_host([3.0, -1.0])
        reactant = relaxed_muon_supercell(ferrimagnet, COF2_SUPERCELL, COF2_4C)

        assert _cof2_paths(ferrimagnet, COF2_4C, COF2_4C) == [3.18, 3.32, 3.32]
        assert eb.hop_symmetry_operations(ferrimagnet, reactant).lowers_crystal_symmetry

    def test_alignment_uses_spin_flipping_operations_in_an_antiferromagnet(self) -> None:
        # The 1.59 A hop ends beside the other Co sublattice: only an operation that
        # flips every spin moves the relaxed 4c endpoint onto it.
        antiferromagnet = magnetic_cof2_host([3.0, -3.0])
        reactant = relaxed_muon_supercell(antiferromagnet, COF2_SUPERCELL, COF2_4C)
        hop = _cof2_4c_hop(antiferromagnet, 1.59)

        prepared = prepare_transition_state_structures(
            pristine_structure=antiferromagnet,
            reactant_structure=reactant,
            product_structure=reactant,
            reactant_anchor_fractional=hop.start_fractional,
            product_anchor_fractional=hop.end_fractional,
        )

        end = np.subtract(prepared.product.fractional_positions[-1], hop.end_fractional)
        assert np.allclose(_periodic(end), 0.0, atol=1e-6)

    def test_alignment_refuses_an_anchor_outside_the_magnetic_orbit(self) -> None:
        ferrimagnet = magnetic_cof2_host([3.0, -1.0])
        reactant = relaxed_muon_supercell(ferrimagnet, COF2_SUPERCELL, COF2_4C)
        hop = _cof2_4c_hop(magnetic_cof2_host([3.0, -3.0]), 1.59)

        with pytest.raises(EnergyBarrierError, match="change the host.s magnetic order"):
            prepare_transition_state_structures(
                pristine_structure=ferrimagnet,
                reactant_structure=reactant,
                product_structure=reactant,
                reactant_anchor_fractional=hop.start_fractional,
                product_anchor_fractional=hop.end_fractional,
            )

    def test_stored_hops_match_the_path_they_are_equivalent_to(self) -> None:
        host = magnetic_cof2_host(None)
        reactant = relaxed_muon_supercell(host, COF2_SUPERCELL, COF2_4C)
        paths = enumerate_distinct_muon_paths(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=reactant,
            max_distance_ang=PAIR_ORBIT_CUTOFF_ANG,
        )
        shift = np.asarray([0.5, 0.5, 0.5])  # one host lattice vector along each axis
        reversed_hop = (paths[2].end_fractional, paths[2].start_fractional)
        shifted_hop = (
            np.mod(np.add(paths[3].start_fractional, shift), 1.0),
            np.mod(np.add(paths[3].end_fractional, shift), 1.0),
        )
        unrelated = (paths[0].start_fractional, (0.1, 0.2, 0.3))

        assert eb.equivalent_path_indexes(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=reactant,
            paths=paths,
            hops=[reversed_hop, shifted_hop, unrelated],
        ) == [2, 3, None]

    def test_hexagonal_neb_midpoint_follows_the_nearest_image_of_the_path(self) -> None:
        # The intermediate image must sit halfway along the hop the path was measured
        # along, not the longer one the per-component fractional fold picks.
        host = hcp_host()
        site = _generic_sites()[2]
        reactant = relaxed_muon_supercell(host, HCP_SUPERCELL, site)
        paths = enumerate_distinct_muon_paths(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=reactant,
            max_distance_ang=PAIR_ORBIT_CUTOFF_ANG,
        )
        lattice = np.asarray(reactant.lattice_vectors, dtype=float)

        def folded_length(path: Any) -> float:
            hop = _periodic(np.subtract(path.end_fractional, path.start_fractional))
            return float(np.linalg.norm(hop @ lattice))

        skewed = [path for path in paths if folded_length(path) > path.length_ang + 1e-3]
        assert skewed
        for path in skewed:
            prepared = prepare_transition_state_structures(
                pristine_structure=host,
                reactant_structure=reactant,
                product_structure=reactant,
                reactant_anchor_fractional=path.start_fractional,
                product_anchor_fractional=path.end_fractional,
            )
            start = _structure_to_atoms(prepared.reactant, require_muon=True)
            midpoint = _linear_midpoint_atoms(
                start, _structure_to_atoms(prepared.product, require_muon=True)
            )
            half_hop = (
                midpoint.get_scaled_positions(wrap=False)[-1] - start.get_scaled_positions()[-1]
            ) @ lattice
            assert np.linalg.norm(half_hop) == pytest.approx(path.length_ang / 2, abs=1e-6)

    @pytest.mark.parametrize(
        ("hop", "either_sense", "label"),
        [
            ((0.0, 0.0, 2.0), False, "along c"),
            ((0.0, 0.0, -2.0), False, "along -c"),
            ((0.0, 0.0, -2.0), True, "along c"),
            ((1.5, -1.5, 0.0), False, "along [1 -1 0]"),
            ((-1.5, 1.5, 0.0), True, "along [1 -1 0]"),
            ((1.0, 2.0, 0.0), False, "along [1 2 0]"),
            ((1.0, 0.37, 0.0), False, "along [1 0.37 0]"),
            ((1.0, 0.001, 0.0), False, "along a"),
            ((0.0, 0.0, 0.0), False, ""),
        ],
    )
    def test_hop_direction_label(self, hop, either_sense, label) -> None:
        lattice = np.diag([3.0, 3.0, 8.0])
        assert eb.hop_direction_label(hop, lattice, either_sense=either_sense) == label

    def test_hop_direction_label_uses_the_axes_of_the_reference_lattice(self) -> None:
        # Along the hexagonal a + b diagonal, in Cartesian components that are not a ratio.
        hexagonal = np.array(
            [[3.0, 0.0, 0.0], [-1.5, 3.0 * np.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 5.0]]
        )
        assert eb.hop_direction_label(hexagonal[0] + hexagonal[1], hexagonal) == "along [1 1 0]"

    def test_hop_cartesian_vector_takes_the_nearest_image_of_the_end(self) -> None:
        lattice = np.diag([4.0, 4.0, 4.0])
        vector = eb.hop_cartesian_vector((0.9, 0.0, 0.0), (0.1, 0.0, 0.0), lattice)
        assert vector == pytest.approx([0.8, 0.0, 0.0])

    def test_band_distances_of_a_two_image_band_take_the_norm_over_all_atoms(self) -> None:
        images = [
            _band_image(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
            _band_image(((0.3, 0.0, 0.0), (1.0, 1.4, 1.0))),
        ]

        # sqrt(0.3^2 + 0.4^2): neither the sum over the atoms (0.7) nor one atom's move.
        assert eb.band_distances_ang(images) == pytest.approx([0.0, 0.5])

    def test_band_distances_accumulate_along_the_band_rather_than_measuring_from_its_start(
        self,
    ) -> None:
        images = [
            _band_image(((0.0, 0.0, 0.0),)),
            _band_image(((1.0, 0.0, 0.0),)),
            _band_image(((1.0, 1.0, 0.0),)),
        ]

        assert eb.band_distances_ang(images) == pytest.approx([0.0, 1.0, 2.0])

    def test_band_distances_take_the_nearest_image_of_an_atom_crossing_the_cell(self) -> None:
        images = [_band_image(((3.9, 0.0, 0.0),)), _band_image(((0.1, 0.0, 0.0),))]

        assert eb.band_distances_ang(images) == pytest.approx([0.0, 0.2])

    def test_band_distances_take_the_nearest_image_in_a_skewed_cell(self) -> None:
        skewed = ((4.0, 0.0, 0.0), (-3.6, 2.0, 0.0), (0.0, 0.0, 4.0))
        images = [
            _band_image(((0.0, 0.0, 0.0),), cell=skewed),
            _band_image(((3.42, -0.9, 0.0),), cell=skewed),
        ]

        # Folding each fractional component alone keeps (0.45, -0.45, 0), 3.54 Å long.
        assert eb.band_distances_ang(images) == pytest.approx([0.0, np.hypot(0.58, 0.9)])

    def test_band_distances_of_one_image_and_of_none(self) -> None:
        assert eb.band_distances_ang([_band_image(((0.0, 0.0, 0.0),))]) == [0.0]
        assert eb.band_distances_ang([]) == []

    def test_band_distances_refuse_images_with_other_atoms_or_another_cell(self) -> None:
        first = _band_image(((0.0, 0.0, 0.0),), species=("H",))

        with pytest.raises(EnergyBarrierError, match="same atoms"):
            eb.band_distances_ang([first, _band_image(((0.0, 0.0, 0.0),), species=("Si",))])
        flat = ((4.0, 0.0, 0.0), (8.0, 0.0, 0.0), (0.0, 0.0, 4.0))
        with pytest.raises(EnergyBarrierError):
            eb.band_distances_ang([_band_image(((0.0, 0.0, 0.0),), cell=flat)] * 2)
        # 5e-5 Å on one component is a different cell however large the component is.
        drifted = ((4.00005, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
        with pytest.raises(EnergyBarrierError, match="same simulation cell"):
            eb.band_distances_ang([first, _band_image(((0.0, 0.0, 0.0),), cell=drifted)])
        with pytest.raises(EnergyBarrierError, match="same simulation cell"):
            eb.band_distances_ang(
                [first, _band_image(((0.0, 0.0, 0.0),), cell=tuple(np.eye(3) * 4.1))]
            )

    @pytest.mark.parametrize(
        ("fixture", "total_ang"),
        [("gdru2si2/GdRu2Si2_12_neb.ts", 2.01508), ("neb_path.ts", 1.56810)],
    )
    def test_band_distances_normalise_to_castep_reaction_coordinate(
        self, fixture: str, total_ang: float
    ) -> None:
        images = parse_transition_state_file(_FIXTURES / fixture).images

        distances = np.array(eb.band_distances_ang(images))

        assert distances[-1] == pytest.approx(total_ang, abs=5e-5)
        assert distances / distances[-1] == pytest.approx(
            [image.reaction_coordinate for image in images], abs=1e-7
        )

    def test_site_1s_phonons_turn_onto_its_relaxed_cell_by_swapping_x_and_y(self) -> None:
        """Its phonons hold the muon at (0, 0.25, 0.93); its relaxed cell at (0.25, 0, 0.07)."""

        rotation = eb.site_image_rotation(
            pristine_structure=gdru2si2_host(),
            site_structure=_phonon_site(1),
            image_cartesian=_relaxed_muon(1),
        )

        assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-9)
        assert np.abs(rotation) == pytest.approx(
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), abs=1e-9
        )

    def test_site_2s_phonons_are_already_at_its_relaxed_image(self) -> None:
        """0.03 Å apart: the identity, or the site's own mirror x <-> y."""

        rotation = eb.site_image_rotation(
            pristine_structure=gdru2si2_host(),
            site_structure=_phonon_site(2),
            image_cartesian=_relaxed_muon(2),
        )

        swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(rotation, np.eye(3)) or np.allclose(rotation, swap)

    def test_a_position_that_is_no_image_of_the_site_is_refused(self) -> None:
        with pytest.raises(eb.EnergyBarrierError, match="not symmetry-equivalent"):
            eb.site_image_rotation(
                pristine_structure=gdru2si2_host(),
                site_structure=_phonon_site(2),
                image_cartesian=(2.0, 3.0, 4.0),
            )


# --- Profiles, locus evaluation, snapping & plane clipping --------------------------


class _AnalyticUepField:
    """Minimal UepField-compatible analytic potential for deterministic locus-snapping tests."""

    def __init__(self, lattice: np.ndarray, func: Any) -> None:
        self._lattice = np.asarray(lattice, dtype=float)
        self._func = func

    @property
    def lattice_vectors(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(tuple(float(v) for v in row) for row in self._lattice)

    def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        vals = np.asarray([float(self._func(row)) for row in pts], dtype=float)
        zeros = np.zeros_like(vals)
        return vals, vals, zeros


def _si2_supercell_hop() -> tuple[Structure, SymmetryLocus, tuple, tuple]:
    """A 2×1×1 supercell of the Si2 UEP fixture's cell, a hop in it and a line locus."""

    lattice = np.asarray(si2_uep_field().lattice_vectors, dtype=float)
    supercell_lattice = lattice.copy()
    supercell_lattice[0] *= 2.0
    supercell = host_structure(
        label="Si2 2×1×1",
        lattice=supercell_lattice.tolist(),
        species=("Si",) * 4,
        positions=((0, 0, 0), (0.5, 0, 0), (0.125, 0.25, 0.25), (0.625, 0.25, 0.25)),
    )
    start, end = (0.25, 0.5, 0.5), (0.375, 0.75, 0.75)
    mid = (np.asarray(start) + np.asarray(end)) / 2.0
    locus = SymmetryLocus(
        dimension=1,
        fractional_position=tuple(mid),
        cartesian_position_ang=tuple(mid @ supercell_lattice),
        distance_ang=0.0,
        basis_cartesian=np.array([[0.0, 0.0, 1.0]]),
        constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        operation_count=1,
    )
    return supercell, locus, start, end


class TestEnergyBarriersCandidateDiscoveryAndUepProfiles:
    # --- Stationary-point classification extensions in science.uep ----------------------

    def test_stationary_point_classification_distinguishes_first_and_higher_order_saddles(
        self,
    ) -> None:
        minimum = classify_stationary_point(np.diag([1.2, 2.5, 3.8]))
        assert minimum.label == "minimum"
        assert minimum.saddle_order == 0
        assert minimum.is_first_order_saddle is False
        assert minimum.is_higher_order_saddle is False

        first_order = classify_stationary_point(np.diag([-1.5, 2.0, 3.0]))
        assert first_order.label == "saddle"
        assert first_order.saddle_order == 1
        assert first_order.is_first_order_saddle is True
        assert first_order.is_higher_order_saddle is False

        ridge = classify_hessian_eigenvalues([-2.0, -0.8, 3.0])
        assert ridge.label == "saddle"
        assert ridge.saddle_order == 2
        assert ridge.is_first_order_saddle is False
        assert ridge.is_higher_order_saddle is True

        # Signed phonon frequencies in cm^-1 (negative = imaginary mode).
        phonon_ts = classify_stationary_point_from_frequencies([-310.0, 420.0, 890.0])
        assert phonon_ts.is_first_order_saddle is True
        assert phonon_ts.negative_count == 1

    # --- Deterministic transition-state candidate discovery -----------------------------

    def test_enumerate_ts_candidates_handles_boundary_crossing_hop_and_ranking_in_i4mmm(
        self,
    ) -> None:
        # Synthetic I4/mmm host (GdRu2Si2 conventional cell) with a boundary-crossing hop along a.
        host = gdru2si2_host()
        site_a = (0.0, 0.5, 0.0)  # 2b
        reactant = relaxed_muon_supercell(host, (2, 2, 1), site_a)
        # Boundary-crossing hop in the 2x2x1 supercell: (0.9, 0.25, 0.0) -> (0.1, 0.25, 0.0)
        # Using two equivalent 4e-like / general sites mirrored across x = 0 (supercell x = 1.0).
        start_super = (0.90, 0.25, 0.0)
        end_super = (0.10, 0.25, 0.0)
        # Build reactant/product with muon at start_super and end_super.
        r_pos = [list(row) for row in reactant.fractional_positions]
        r_pos[-1] = list(start_super)
        p_pos = [list(row) for row in reactant.fractional_positions]
        p_pos[-1] = list(end_super)
        r_struct = Structure(
            label="R",
            lattice_vectors=reactant.lattice_vectors,
            species=list(reactant.species),
            fractional_positions=r_pos,
        )
        p_struct = Structure(
            label="P",
            lattice_vectors=reactant.lattice_vectors,
            species=list(reactant.species),
            fractional_positions=p_pos,
        )

        candidates = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=r_struct,
            product_structure=p_struct,
            start_fractional=start_super,
            end_fractional=end_super,
        )

        assert candidates
        assert all(isinstance(cand, TransitionStateCandidate) for cand in candidates)
        # Exact unwrapped periodic endpoint pair (f_A, f_B + m) is preserved.
        assert candidates[0].start_fractional == pytest.approx(start_super, abs=1e-12)
        assert candidates[0].end_fractional == pytest.approx((1.10, 0.25, 0.0), abs=1e-12)
        # Top candidate is the 0D high-symmetry midpoint (1.0, 0.25, 0.0) -> wrapped (0.0, 0.25, 0.0) = host 4c.
        top = candidates[0]
        assert top.symmetry_constraint_count == 3
        assert top.locus_dimension == 0
        assert top.exchanges_endpoints is True
        assert top.unwrapped_fractional_position == pytest.approx((1.0, 0.25, 0.0), abs=1e-9)
        assert top.fractional_position == pytest.approx((0.0, 0.25, 0.0), abs=1e-9)
        assert top.reaction_coordinate == pytest.approx(0.5, abs=1e-6)
        assert top.path_length_ang == pytest.approx(
            0.2 * host.lattice_vectors[0][0] * 2.0, abs=1e-6
        )
        assert top.wyckoff_label == "4c"

        # Candidates are deduplicated (> 1e-3 A apart) and ordered: clear of the host, off
        # the endpoints, by verdict in search order; then the distance to the finite
        # unwrapped hop segment; then the fractional position.
        lattice = np.asarray(r_struct.lattice_vectors, dtype=float)
        for i, left in enumerate(candidates):
            for right in candidates[i + 1 :]:
                assert (
                    nearest_image_distance(
                        left.fractional_position, right.fractional_position, lattice
                    )
                    > 1e-3 - 1e-9
                )
        verdict_order = list(SiteVerdict)
        ranking_keys = [
            (
                c.clearance_ang < eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG,
                c.on_endpoint,
                verdict_order.index(c.verdict),
                round(float(c.hop_distance_ang), 4),
                tuple(round(value, 6) for value in c.fractional_position),
            )
            for c in candidates
        ]
        assert ranking_keys == sorted(ranking_keys)

    def test_enumerate_ts_candidates_finds_oblique_p_bar_1_inversion_and_avoids_blocking_atom(
        self,
    ) -> None:
        # Oblique triclinic P-1 host with inversion centres at 0.5-multiples; Si occupies (0,0,0)
        # while (0.5, 0.0, 0.0) is an unoccupied 0D inversion TS for a symmetric hop.
        p_bar_1 = host_structure(
            label="Triclinic P-1",
            lattice=[[4.4, 0.0, 0.0], [-2.2, 3.8, 0.0], [0.8, 0.5, 4.1]],
            species=("Si", "O", "O"),
            positions=((0.0, 0.0, 0.0), (0.21, 0.34, 0.17), (0.79, 0.66, 0.83)),
        )
        start_host = (0.35, 0.10, 0.05)
        end_host = (0.65, 0.90, 0.95)  # inversion image across (0.5, 0.0, 0.0)!
        reactant = relaxed_muon_supercell(p_bar_1, (1, 1, 1), start_host)
        product = relaxed_muon_supercell(p_bar_1, (1, 1, 1), end_host)

        candidates = enumerate_transition_state_candidates(
            pristine_structure=p_bar_1,
            reactant_structure=reactant,
            product_structure=product,
        )

        assert candidates
        top = candidates[0]
        assert top.locus_dimension == 0
        assert top.symmetry_constraint_count == 3
        assert top.exchanges_endpoints is True
        assert top.fractional_position == pytest.approx((0.5, 0.0, 0.0), abs=1e-9)
        assert top.unwrapped_fractional_position == pytest.approx((0.5, 0.0, 0.0), abs=1e-9)
        assert top.reaction_coordinate == pytest.approx(0.5, abs=1e-6)

    @pytest.mark.parametrize(
        "end_host",
        [(0.65, 0.90, 0.95), (2.65, 0.90, 0.95)],
        ids=["in-the-cell", "longer-than-the-cell"],
    )
    def test_enumerate_ts_candidates_measures_corridor_distances_in_batches(
        self, end_host, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The corridor Wyckoff search and the candidate deduplication measure nearest-image
        # distances a batch at a time. One pair at a time, a 12 A hop made about 640,000
        # scalar calls; only the two endpoint checks remain.
        p_bar_1 = host_structure(
            label="Triclinic P-1",
            lattice=[[4.4, 0.0, 0.0], [-2.2, 3.8, 0.0], [0.8, 0.5, 4.1]],
            species=("Si", "O", "O"),
            positions=((0.0, 0.0, 0.0), (0.21, 0.34, 0.17), (0.79, 0.66, 0.83)),
        )
        start_host = (0.35, 0.10, 0.05)
        reactant = relaxed_muon_supercell(p_bar_1, (1, 1, 1), start_host)
        product = relaxed_muon_supercell(p_bar_1, (1, 1, 1), end_host)
        calls: list[object] = []
        scalar = eb.nearest_image_distance
        monkeypatch.setattr(
            eb, "nearest_image_distance", lambda *args: calls.append(args) or scalar(*args)
        )

        candidates = enumerate_transition_state_candidates(
            pristine_structure=p_bar_1,
            reactant_structure=reactant,
            product_structure=product,
            start_fractional=start_host,
            end_fractional=end_host,
        )

        assert any("wyckoff" in cand.generating_methods for cand in candidates)
        assert len(calls) <= 2

    def test_enumerate_ts_candidates_respects_collinear_spin_and_bows_around_obstacle_in_p42mnm(
        self,
    ) -> None:
        # CoF2 (P4_2/mnm) 1.59 A hop along c between two 4c sites separated by Co sublattices:
        # With AFM spins [+3, -3] and charge_state=POSITIVE_MUON_CHARGE_STATE, the mirror/rotoinversion exchanging A<->B
        # survives (global spin flip); with muonium (spin-seeded muonium), spin-flipping
        # A<->B operations are excluded, lowering the candidate symmetry!
        afm = magnetic_cof2_host([3.0, -3.0])
        reactant = relaxed_muon_supercell(afm, COF2_SUPERCELL, COF2_4C)
        short_hop = _cof2_4c_hop(afm, 1.59)

        cands_diamag = enumerate_transition_state_candidates(
            pristine_structure=afm,
            reactant_structure=reactant,
            product_structure=reactant,
            start_fractional=short_hop.start_fractional,
            end_fractional=short_hop.end_fractional,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )
        # With charge_state=MUONIUM_CHARGE_STATE, transporting reactant onto an anchor reachable only by a
        # spin-flipping operation must be refused rather than silently flipping the AFM domain.
        with pytest.raises(EnergyBarrierError, match="spin-flipping"):
            prepare_transition_state_structures(
                pristine_structure=afm,
                reactant_structure=reactant,
                product_structure=reactant,
                reactant_anchor_fractional=short_hop.start_fractional,
                product_anchor_fractional=short_hop.end_fractional,
                charge_state=MUONIUM_CHARGE_STATE,
            )
        with pytest.raises(EnergyBarrierError, match="spin-flipping"):
            enumerate_transition_state_candidates(
                pristine_structure=afm,
                reactant_structure=reactant,
                product_structure=reactant,
                start_fractional=short_hop.start_fractional,
                end_fractional=short_hop.end_fractional,
                charge_state=MUONIUM_CHARGE_STATE,
            )
        # Supplying a separately relaxed product structure at the end anchor succeeds and excludes
        # spin-flipping A<->B exchanging operations.
        end_unit = tuple(
            float(v)
            for v in (
                np.asarray(short_hop.end_fractional, dtype=float) * np.asarray(COF2_SUPERCELL)
            )
        )
        product_sep = relaxed_muon_supercell(afm, COF2_SUPERCELL, end_unit)
        cands_muonium = enumerate_transition_state_candidates(
            pristine_structure=afm,
            reactant_structure=reactant,
            product_structure=product_sep,
            start_fractional=short_hop.start_fractional,
            end_fractional=short_hop.end_fractional,
            charge_state=MUONIUM_CHARGE_STATE,
        )

        assert cands_diamag and cands_muonium
        assert any(cand.exchanges_endpoints for cand in cands_diamag)
        assert not any(cand.exchanges_endpoints for cand in cands_muonium)
        # In the 3.32 A blocked hop past a fluorine (0.37 A at midpoint), candidates include higher-clearance bowed paths.
        blocked_hops = [
            p
            for p in enumerate_distinct_muon_paths(
                pristine_structure=magnetic_cof2_host(None),
                reactant_structure=relaxed_muon_supercell(
                    magnetic_cof2_host(None), COF2_SUPERCELL, COF2_4C
                ),
                product_structure=relaxed_muon_supercell(
                    magnetic_cof2_host(None), COF2_SUPERCELL, COF2_4C
                ),
                max_distance_ang=PAIR_ORBIT_CUTOFF_ANG,
            )
            if round(p.length_ang, 2) == 3.32
        ]
        assert len(blocked_hops) == 2
        plain = magnetic_cof2_host(None)
        plain_reactant = relaxed_muon_supercell(plain, COF2_SUPERCELL, COF2_4C)
        # Pick the obstructed 3.32 A hop (midpoint clearance ~ 0.37 A)
        mid_clearances = [
            hop_clearance_profile(
                plain_reactant, h.start_fractional, h.end_fractional, n_points=3
            ).values[1]
            for h in blocked_hops
        ]
        obstructed_hop = blocked_hops[int(np.argmin(mid_clearances))]
        assert min(mid_clearances) < 0.5
        bowed = enumerate_transition_state_candidates(
            pristine_structure=plain,
            reactant_structure=plain_reactant,
            product_structure=plain_reactant,
            start_fractional=obstructed_hop.start_fractional,
            end_fractional=obstructed_hop.end_fractional,
        )
        assert max(cand.clearance_ang for cand in bowed) > 1.0

    def test_clearance_profile_uep_profile_and_locus_evaluation_and_snapping(self) -> None:
        # Simple cubic cell a = 5 A with host atom at (0, 0, 0) and hop (0.5, 0.2, 0.5) -> (0.5, 0.8, 0.5).
        # Note (0.5, 0.5, 0.5) has max clearance from corners; put an obstacle at (0.5, 0.5, 0.5) to force bowing.
        host = host_structure(
            label="ObstacleCube",
            lattice=5.0,
            species=("Si", "Si"),
            positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
        )
        start = (0.5, 0.25, 0.5)
        end = (0.5, 0.75, 0.5)

        straight = hop_clearance_profile(host, start, end, n_points=11)
        assert isinstance(straight, HopProfile)
        assert straight.unit == "Å"
        assert len(straight.values) == 11
        assert straight.values[5] == pytest.approx(0.0, abs=1e-12)  # hits body-centre Si at s = 0.5

        detour = hop_clearance_profile(
            host, start, end, via_fractional=(0.5, 0.5, 0.2), n_points=11
        )
        assert detour.distances_ang[-1] > straight.distances_ang[-1]
        assert min(detour.values) > 0.9
        assert detour.values[5] == pytest.approx(1.5, abs=1e-12)

        # Bisecting 2D mirror plane y = 0.5 perpendicular to hop along y.
        mirror_y = (np.diag([1.0, -1.0, 1.0]), np.zeros(3))
        locus_2d = project_to_symmetry_locus((0.5, 0.5, 0.5), [mirror_y], host.lattice_vectors)
        assert locus_2d is not None and locus_2d.dimension == 2

        eval0 = evaluate_locus_position(
            locus_2d, (0.0, 0.0), host, start_fractional=start, end_fractional=end
        )
        assert isinstance(eval0, LocusEvaluation)
        assert eval0.clearance_ang == pytest.approx(0.0, abs=1e-12)

        snapped_clr = snap_locus_to_max_clearance(
            locus_2d, host, start_fractional=start, end_fractional=end
        )
        assert snapped_clr.clearance_ang > 1.2
        assert snapped_clr.fractional_position[1] == pytest.approx(0.5, abs=1e-12)

        # Analytic UEP with saddle at (2.5, 2.5, 1.5) (min along x/z around (2.5, 1.5), max along y at y=2.5).
        # V(x, y, z) = -(y - 2.5)^2 + (x - 2.5)^2 + (z - 1.5)^2
        analytic_field: Any = _AnalyticUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: -((r[1] - 2.5) ** 2) + (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
        )
        # 1. Transverse 2D plane y = 2.5: auto mode minimises V -> lands at (2.5, 2.5, 1.5).
        snapped_trans = snap_locus_to_uep_optimum(
            locus_2d, host, analytic_field, start_fractional=start, end_fractional=end
        )
        assert snapped_trans.cartesian_position_ang == pytest.approx((2.5, 2.5, 1.5), abs=5e-2)

        # 2. Longitudinal 1D line x = 2.5, z = 1.5 along y: auto mode maximises V -> lands at y = 2.5!
        rot_y = (np.diag([-1.0, 1.0, -1.0]), np.zeros(3))
        locus_1d_long = SymmetryLocus(
            dimension=1,
            fractional_position=(0.5, 0.5, 0.3),
            cartesian_position_ang=(2.5, 2.5, 1.5),
            distance_ang=0.0,
            basis_cartesian=np.array([[0.0, 1.0, 0.0]]),
            constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            operation_count=1,
        )
        _ = rot_y
        snapped_long = snap_locus_to_uep_optimum(
            locus_1d_long,
            host,
            analytic_field,
            start_fractional=(0.5, 0.25, 0.3),
            end_fractional=(0.5, 0.75, 0.3),
        )
        assert snapped_long.cartesian_position_ang == pytest.approx((2.5, 2.5, 1.5), abs=2e-2)

        # 3. Longitudinal 2D mirror plane x = 2.5 containing the hop along y and transverse z:
        # auto mode solves minimax saddle -> lands near (2.5, 2.5, 1.5)!
        mirror_x = (np.diag([-1.0, 1.0, 1.0]), np.zeros(3))
        locus_2d_long = project_to_symmetry_locus((0.5, 0.5, 0.3), [mirror_x], host.lattice_vectors)
        assert locus_2d_long is not None
        snapped_saddle = snap_locus_to_uep_optimum(
            locus_2d_long,
            host,
            analytic_field,
            start_fractional=(0.5, 0.25, 0.3),
            end_fractional=(0.5, 0.75, 0.3),
        )
        assert snapped_saddle.cartesian_position_ang == pytest.approx((2.5, 2.5, 1.5), abs=0.2)

        # Real distributable Si2 UEP fixture profile check.
        si2_field = si2_uep_field()
        uep_prof = hop_uep_profile(
            si2_field,
            (0.5, 0.5, 0.5),
            (0.75, 0.75, 0.75),
            n_points=9,
            relative_to_start=True,
        )
        assert uep_prof.unit == "eV"
        assert uep_prof.values[0] == pytest.approx(0.0, abs=1e-12)
        assert all(np.isfinite(uep_prof.values))

    def test_uep_in_a_registered_supercell_keeps_its_values(self) -> None:
        """Profile, readout and snap in a supercell of the UEP's cell, pinned to their values."""

        field = si2_uep_field()
        supercell, locus, start, end = _si2_supercell_hop()
        assert uep_registered(field.lattice_vectors, supercell.lattice_vectors)

        profile = hop_uep_profile(
            field, start, end, n_points=7, lattice_vectors=supercell.lattice_vectors
        )
        assert profile.values == pytest.approx(
            [-9.219730094, -9.170948645, -9.137506171, -9.137334856]
            + [-9.137506171, -9.170948645, -9.219730094],
            abs=1e-8,
        )
        readout = evaluate_locus_position(
            locus, (0.3,), supercell, start_fractional=start, end_fractional=end, uep_field=field
        )
        assert readout.uep_potential_ev == pytest.approx(-9.019788953860303, abs=1e-9)
        snapped = snap_locus_to_uep_optimum(
            locus, supercell, field, start_fractional=start, end_fractional=end
        )
        assert snapped.cartesian_position_ang == pytest.approx(
            (3.369330625, 3.369330625, 4.941765137), abs=1e-8
        )
        assert snapped.uep_potential_ev == pytest.approx(-0.2979742424342826, abs=1e-9)

    def test_uep_in_an_unregistered_cell_is_refused(self) -> None:
        """A cell that is no supercell of the UEP's cell is never read in the field."""

        field = si2_uep_field()
        supercell, locus, start, end = _si2_supercell_hop()
        lattice = np.asarray(supercell.lattice_vectors, dtype=float)
        lattice[2] *= 1.3
        unregistered = Structure(
            label="Not a supercell",
            lattice_vectors=lattice.tolist(),
            species=list(supercell.species),
            fractional_positions=[list(p) for p in supercell.fractional_positions],
        )
        assert not uep_registered(field.lattice_vectors, unregistered.lattice_vectors)
        # Near a cell is not the cell: a 10 % longer vector is no identity supercell.
        assert not uep_registered(np.diag([5.0, 5.0, 5.5]), np.diag([5.0, 5.0, 5.0]))
        assert uep_registered(np.diag([5.0, 5.0, 5.0]), np.diag([10.0, 5.0, 5.0]))
        assert uep_registered(np.diag([5.0, 5.0, 5.0]), np.diag([10.0009, 5.0, 5.0]))
        assert not uep_registered(np.diag([5.0, 5.0, 5.0]), np.diag([10.0011, 5.0, 5.0]))

        with pytest.raises(EnergyBarrierError, match="not registered"):
            hop_uep_profile(
                field, start, end, n_points=7, lattice_vectors=unregistered.lattice_vectors
            )
        with pytest.raises(EnergyBarrierError, match="not registered"):
            evaluate_locus_position(
                locus,
                (0.3,),
                unregistered,
                start_fractional=start,
                end_fractional=end,
                uep_field=field,
            )
        with pytest.raises(EnergyBarrierError, match="not registered"):
            snap_locus_to_uep_optimum(
                locus, unregistered, field, start_fractional=start, end_fractional=end
            )

    def test_clip_plane_to_cell_mesh_handles_cube_hexagon_triangle_oblique_and_miss(self) -> None:
        cube = np.diag([4.0, 4.0, 4.0])

        # (001) mid-plane -> square (4 verts, 2 faces, 4 border segments).
        verts, faces, borders = clip_plane_to_cell_mesh(
            cube, anchor_fractional=(0.5, 0.5, 0.5), normal_cartesian=(0.0, 0.0, 1.0)
        )
        assert verts.shape == (4, 3)
        assert faces.shape == (2, 3)
        assert len(borders) == 4
        np.testing.assert_allclose(verts[:, 2], 2.0, atol=1e-12)

        # (111) through cube centre -> regular hexagon (6 verts, 4 faces, 6 borders).
        verts_hex, faces_hex, borders_hex = clip_plane_to_cell_mesh(
            cube, anchor_fractional=(0.5, 0.5, 0.5), normal_fractional=(1.0, 1.0, 1.0)
        )
        assert verts_hex.shape == (6, 3)
        assert faces_hex.shape == (4, 3)
        assert len(borders_hex) == 6
        # All 6 border edges of the regular hexagon have identical length 2*sqrt(2).
        edge_lengths = [float(np.linalg.norm(np.subtract(seg[1], seg[0]))) for seg in borders_hex]
        assert edge_lengths == pytest.approx([2.0 * np.sqrt(2.0)] * 6, abs=1e-9)

        # (111) corner slice -> triangle (3 verts, 1 face, 3 borders).
        verts_tri, faces_tri, borders_tri = clip_plane_to_cell_mesh(
            cube, anchor_fractional=(0.1, 0.1, 0.1), normal_cartesian=(1.0, 1.0, 1.0)
        )
        assert verts_tri.shape == (3, 3)
        assert faces_tri.shape == (1, 3)
        assert len(borders_tri) == 3

        # Plane outside cell -> empty mesh.
        verts_empty, faces_empty, borders_empty = clip_plane_to_cell_mesh(
            cube, anchor_fractional=(0.0, 0.0, 1.5), normal_cartesian=(0.0, 0.0, 1.0)
        )
        assert verts_empty.shape == (0, 3)
        assert faces_empty.shape == (0, 3)
        assert borders_empty == ()

        # Oblique triclinic cell clipped with a 2D SymmetryLocus.
        oblique = np.array([[4.0, 0.0, 0.0], [-2.0, 3.5, 0.0], [1.0, 0.6, 4.2]])
        mirror = (np.diag([1.0, 1.0, -1.0]), np.zeros(3))
        # Build a plane through (0.5, 0.5, 0.5) with Cartesian normal along c* (normal_fractional = (0, 0, 1)).
        _ = mirror
        verts_ob, faces_ob, borders_ob = clip_plane_to_cell_mesh(
            oblique, anchor_fractional=(0.5, 0.5, 0.5), normal_fractional=(0.0, 0.0, 1.0)
        )
        assert verts_ob.shape == (4, 3)
        assert faces_ob.shape == (2, 3)
        assert len(borders_ob) == 4
        frac_ob = verts_ob @ np.linalg.inv(oblique)
        assert np.all(frac_ob >= -1e-9) and np.all(frac_ob <= 1.0 + 1e-9)
        np.testing.assert_allclose(frac_ob[:, 2], 0.5, atol=1e-12)

    # --- Seeded intermediate structures (relaxed TS & pinned-muon IDPP) -----------------

    def test_seeded_intermediate_carries_relaxed_ts_with_operation_permutation_spins_and_unwrapping(
        self,
    ) -> None:
        # Antiferromagnetic CoF2 supercell with boundary-crossing endpoints across z = 0/1.
        afm = magnetic_cof2_host([3.0, -3.0])
        # 1x1x2 supercell (12 host atoms + 1 muon = 13 atoms).
        base_super = relaxed_muon_supercell(afm, (1, 1, 2), COF2_4C)
        # Assign AFM spins matching CoF2: Co atoms alternate +3, -3; F and H:mu have 0.
        host_spins = [3.0, -3.0, 0.0, 0.0, 0.0, 0.0] * 2 + [0.0]
        lattice = np.asarray(base_super.lattice_vectors, dtype=float)

        # Boundary-crossing hop along z across z = 0 (supercell z = 0.90 -> 0.10, midpoint at z = 1.0 / 0.0).
        r_frac = [list(row) for row in base_super.fractional_positions]
        p_frac = [list(row) for row in base_super.fractional_positions]
        r_frac[-1] = [0.0, 0.5, 0.90]
        p_frac[-1] = [0.0, 0.5, 0.10]
        reactant = Structure(
            label="R",
            lattice_vectors=base_super.lattice_vectors,
            species=list(base_super.species),
            fractional_positions=r_frac,
            properties={"atomic_spins": list(host_spins)},
        )
        product = Structure(
            label="P",
            lattice_vectors=base_super.lattice_vectors,
            species=list(base_super.species),
            fractional_positions=p_frac,
            properties={"atomic_spins": list(host_spins)},
        )

        # Construct a relaxed TS at a symmetry-equivalent image: apply a 90-deg screw/rotation + shift
        # that swaps x <-> y and shifts z -> z + 0.25 (putting muon at (0.5, 0.0, 0.25), while swapping
        # Co(+3) <-> Co(-3)!), displace the host F nearest the muon outward, AND shuffle host atom order!
        ts_base_frac = np.asarray(base_super.fractional_positions, dtype=float)
        ts_base_frac[-1] = [0.0, 0.5, 0.0]  # target TS in reactant frame
        # Give a distinctive local host displacement around the TS (move F atom index 2 by +0.03 along x).
        ts_base_frac[2, 0] += 0.03

        # Apply P4_2/mnm 4_2 screw operation in 1x1x2 supercell: R = [[0,-1,0],[1,0,0],[0,0,1]], t = [0.5, 0.5, 0.25]
        # which maps Co(+3) <-> Co(-3) (global spin flip!).
        rot_op = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        trans_op = np.array([0.5, 0.5, 0.25])
        ts_rot_frac = np.mod(ts_base_frac @ rot_op.T + trans_op, 1.0)
        # Flip spins on the rotated TS (simulating a TS run with opposite AFM domain) and shuffle atoms.
        ts_rot_spins = [-s for s in host_spins]
        shuffle = [5, 2, 11, 0, 8, 1, 7, 12, 3, 9, 4, 10, 6]  # muon moved from index 12 to index 7!
        relaxed_ts = Structure(
            label="RelaxedTS",
            lattice_vectors=base_super.lattice_vectors,
            species=[base_super.species[i] for i in shuffle],
            fractional_positions=[ts_rot_frac[i].tolist() for i in shuffle],
            properties={"atomic_spins": [ts_rot_spins[i] for i in shuffle]},
        )

        # 1. With a positive muon: carries (R, t + m), reorders to reactant's exact atom order,
        # flips spins to match reactant, and unwraps the muon to (0.0, 0.5, 1.0) between 0.90 and 1.10!
        seeded = seeded_intermediate_structure(
            reactant,
            product,
            ts_fractional=(0.0, 0.5, 0.0),
            relaxed_ts_structure=relaxed_ts,
            pristine_structure=afm,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )

        assert seeded.species == reactant.species
        assert seeded.properties["atomic_spins"] == pytest.approx(host_spins, abs=1e-9)
        # Muon is unwrapped near z = 1.0 (midpoint of reactant z = 0.90 and unwrapped product z = 1.10).
        assert seeded.fractional_positions[-1] == pytest.approx([0.0, 0.5, 1.0], abs=1e-9)
        # Every host atom is unwrapped close to reactant/product midpoint (no 1-cell jump!),
        # and the local F displacement (~0.03 * a = 0.14 A) is preserved in the aligned intermediate!
        r_arr = np.asarray(reactant.fractional_positions, dtype=float)
        s_arr = np.asarray(seeded.fractional_positions, dtype=float)
        host_disps = np.linalg.norm((s_arr[:-1] - r_arr[:-1]) @ lattice, axis=1)
        assert float(np.max(host_disps)) == pytest.approx(
            0.03 * afm.lattice_vectors[0][0], abs=1e-5
        )
        assert int(np.count_nonzero(host_disps > 1e-4)) == 1

        # 2. With muonium: spin-flipping operation is refused!
        with pytest.raises(EnergyBarrierError, match="spin|symmetry-equivalent"):
            seeded_intermediate_structure(
                reactant,
                product,
                ts_fractional=(0.0, 0.5, 0.0),
                relaxed_ts_structure=relaxed_ts,
                pristine_structure=afm,
                charge_state=MUONIUM_CHARGE_STATE,
            )

    def test_seeded_intermediate_pins_muon_before_idpp_and_preserves_seed_on_fallback(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        reactant, product = _overlapping_midpoint_endpoints()
        # Explicit off-chord TS seed that avoids the blocking Cu at (0.5, 0.30, 0.25).
        ts_seed = (0.50, 0.60, 0.25)
        lattice = np.asarray(reactant.lattice_vectors, dtype=float)

        # 1. Clearance-worsening IDPP fallback: ts_seed at (0.50, 0.60, 0.25) is 1.2 A from Cu while endpoints
        # are only 0.82 A from Cu, so IDPP pulls Cu toward the muon and worsens clearance; the fallback must
        # warn AND preserve the user's explicit ts_seed (never reverting to the unseeded linear midpoint!).
        with caplog.at_level(logging.WARNING, logger="mufinder.science.energy_barriers"):
            seeded = seeded_intermediate_structure(reactant, product, ts_fractional=ts_seed)
        assert seeded.species == reactant.species
        assert nearest_image_distance(seeded.fractional_positions[-1], ts_seed, lattice) < 1e-12
        assert any("reduced the muon-host clearance" in record.message for record in caplog.records)
        caplog.clear()

        # 2. Case where IDPP genuinely improves host clearance around a tight TS seed while keeping muon fixed.
        tight_seed = (
            0.50,
            0.40,
            0.25,
        )  # 0.4 A from Cu at (0.5, 0.30, 0.25), while endpoints are 0.82 A away
        seeded_idpp = seeded_intermediate_structure(reactant, product, ts_fractional=tight_seed)
        assert (
            nearest_image_distance(seeded_idpp.fractional_positions[-1], tight_seed, lattice)
            < 1e-12
        )
        # IDPP pushed the host Cu away from the pinned muon, increasing clearance beyond 0.4 A!
        assert _muon_host_clearance(_structure_to_atoms(seeded_idpp, require_muon=True)) > 0.55

        # 3. Failure fallback: when _seeded_idpp_central_image raises, warning is logged AND ts_seed is preserved!
        def _boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("pinned IDPP diverged")

        monkeypatch.setattr(eb, "_seeded_idpp_central_image", _boom)
        with caplog.at_level(logging.WARNING, logger="mufinder.science.energy_barriers"):
            fallback = seeded_intermediate_structure(reactant, product, ts_fractional=ts_seed)

        assert any("seeded muon" in record.message for record in caplog.records)
        assert nearest_image_distance(fallback.fractional_positions[-1], ts_seed, lattice) < 1e-12

    # --- Imaginary mode tangent angle & basis-independent ridge nudging -----------------

    def test_imaginary_mode_tangent_angle_deg_returns_acute_sign_and_phase_invariant_angle(
        self,
    ) -> None:
        hop = np.array([0.0, 0.0, 2.0])
        assert imaginary_mode_tangent_angle_deg([0.0, 0.0, 1.0], hop) == pytest.approx(
            0.0, abs=1e-12
        )
        assert imaginary_mode_tangent_angle_deg([0.0, 0.0, -3.5], hop) == pytest.approx(
            0.0, abs=1e-12
        )
        assert imaginary_mode_tangent_angle_deg([1.0, 0.0, 0.0], hop) == pytest.approx(
            90.0, abs=1e-12
        )
        assert imaginary_mode_tangent_angle_deg([1.0, 0.0, -1.0], hop) == pytest.approx(
            45.0, abs=1e-12
        )
        # Complex Gamma-point eigenvector with arbitrary global phase.
        phased = np.exp(1j * 1.23) * np.array([1.0, 0.0, 1.0])
        assert imaginary_mode_tangent_angle_deg(phased, hop) == pytest.approx(45.0, abs=1e-12)

        # Truly complex modes (not real up to a global phase) are rejected at any norm scale.
        with pytest.raises(EnergyBarrierError, match="not real up to a global phase"):
            imaginary_mode_tangent_angle_deg([1.0, 1j, 0.0], hop)
        with pytest.raises(EnergyBarrierError, match="not real up to a global phase"):
            imaginary_mode_tangent_angle_deg(1e-7 * np.array([1.0, 1j, 0.0]), hop)

        with pytest.raises(EnergyBarrierError):
            imaginary_mode_tangent_angle_deg([0.0, 0.0, 0.0], hop)

    def test_nudge_along_transverse_imaginary_mode_is_invariant_under_degenerate_basis_rotations(
        self,
    ) -> None:
        base = host_structure(
            label="TS",
            lattice=5.0,
            species=("Si", "H:mu"),
            positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
        )
        hop_tangent = np.array([1.0, 1.0, 0.5])  # general oblique hop direction
        t_hat = hop_tangent / np.linalg.norm(hop_tangent)
        # Construct a 2D degenerate transverse subspace orthogonal to hop_tangent.
        u_vec = np.cross(t_hat, np.array([0.0, 0.0, 1.0]))
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(t_hat, u_vec)
        v_vec /= np.linalg.norm(v_vec)
        q_ref = np.vstack([u_vec, v_vec])  # shape (2, 3)

        step = 0.15
        ref_nudged = nudge_along_transverse_imaginary_mode(
            base,
            q_ref,
            hop_tangent,
            step_ang=step,
            mode_eigenvalues=[-2.5, -2.5],
        )
        lattice = np.asarray(base.lattice_vectors, dtype=float)
        ref_delta = (
            np.asarray(ref_nudged.fractional_positions[1])
            - np.asarray(base.fractional_positions[1])
        ) @ lattice
        assert np.linalg.norm(ref_delta) == pytest.approx(step, abs=1e-12)
        assert abs(float(np.dot(ref_delta, t_hat))) < 1e-12
        # Host atom is untouched.
        assert ref_nudged.fractional_positions[0] == base.fractional_positions[0]

        # Arbitrary proper and improper 2x2 orthogonal rotations U in O(2) of the degenerate doublet
        # must produce the EXACT same nudged structure (including sign!).
        for angle_deg in (17.0, 45.0, 90.0, 137.5, 241.0, 313.0):
            theta = np.radians(angle_deg)
            c, s = float(np.cos(theta)), float(np.sin(theta))
            for reflection in (1.0, -1.0):
                rot_2d = np.array([[c, -reflection * s], [s, reflection * c]])
                rotated_modes = rot_2d @ q_ref
                nudged = nudge_along_transverse_imaginary_mode(
                    base,
                    rotated_modes,
                    hop_tangent,
                    step_ang=step,
                    mode_eigenvalues=[-2.5, -2.5],
                )
                np.testing.assert_allclose(
                    nudged.fractional_positions[1], ref_nudged.fractional_positions[1], atol=1e-13
                )

        # Also test a 2D degenerate subspace containing BOTH the hop chord and one transverse axis
        # (mixed longitudinal + transverse degeneracy): arbitrary O(2) rotations isolate the exact transverse axis!
        mixed_ref = np.vstack([t_hat, u_vec])
        d_mixed_ref = transverse_imaginary_nudge_direction(
            mixed_ref, hop_tangent, mode_eigenvalues=[-1.8, -1.8]
        )
        assert abs(float(np.dot(d_mixed_ref, t_hat))) < 1e-12
        for angle_deg in (23.0, 72.0, 158.0, 290.0):
            theta = np.radians(angle_deg)
            c, s = float(np.cos(theta)), float(np.sin(theta))
            rot_2d = np.array([[c, -s], [s, c]])
            d_rot = transverse_imaginary_nudge_direction(
                rot_2d @ mixed_ref, hop_tangent, mode_eigenvalues=[-1.8, -1.8]
            )
            np.testing.assert_allclose(d_rot, d_mixed_ref, atol=1e-13)

        # Opposite direction_sign=-1 steps in the exact negative direction.
        opp = nudge_along_transverse_imaginary_mode(
            base,
            q_ref,
            hop_tangent,
            step_ang=step,
            direction_sign=-1,
            mode_eigenvalues=[-2.5, -2.5],
        )
        opp_delta = (
            np.asarray(opp.fractional_positions[1]) - np.asarray(base.fractional_positions[1])
        ) @ lattice
        np.testing.assert_allclose(opp_delta, -ref_delta, atol=1e-13)

        # 3D degenerate triplet (local maximum): arbitrary O(3) rotations yield identical transverse nudge.
        d_3d_ref = transverse_imaginary_nudge_direction(
            np.eye(3), hop_tangent, mode_eigenvalues=[-1.0, -1.0, -1.0]
        )
        assert abs(float(np.dot(d_3d_ref, t_hat))) < 1e-12
        rng = np.random.default_rng(42)
        for _ in range(5):
            q_rand, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            d_3d_rot = transverse_imaginary_nudge_direction(
                q_rand, hop_tangent, mode_eigenvalues=[-1.0, -1.0, -1.0]
            )
            np.testing.assert_allclose(d_3d_rot, d_3d_ref, atol=1e-13)

        # Purely longitudinal imaginary mode cannot be nudged transversely.
        with pytest.raises(EnergyBarrierError, match="No transverse imaginary mode"):
            nudge_along_transverse_imaginary_mode(
                base, [t_hat], hop_tangent, mode_eigenvalues=[-3.0]
            )

    def test_idpp_and_candidate_enumeration_preserve_explicit_unwrapped_hops(self) -> None:
        host = host_structure(
            label="Cu", lattice=4.0, species=("Cu",), positions=((0.0, 0.0, 0.0),)
        )
        reactant = relaxed_muon_supercell(host, (1, 1, 1), (0.2, 0.5, 0.5))
        product_wrapped = relaxed_muon_supercell(host, (1, 1, 1), (0.2, 0.5, 0.5))

        # 1. Explicit full-cell hop 0.2 -> 1.2 must interpolate through x ~ 0.7 (not collapse to 0.2!).
        idpp_full = idpp_intermediate_structure(
            reactant,
            product_wrapped,
            start_fractional=(0.2, 0.5, 0.5),
            end_fractional=(1.2, 0.5, 0.5),
        )
        assert idpp_full.fractional_positions[-1][0] == pytest.approx(0.7, abs=0.1)

        cands = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product_wrapped,
            start_fractional=(0.2, 0.5, 0.5),
            end_fractional=(1.2, 0.5, 0.5),
        )
        idpp_cands = [cand for cand in cands if cand.source == "idpp_midpoint"]
        if idpp_cands:
            assert idpp_cands[0].reaction_coordinate == pytest.approx(0.5, abs=0.15)
        assert any(cand.reaction_coordinate == pytest.approx(0.5, abs=0.15) for cand in cands)

        # 2. Half-cell ties (0.25 -> 0.75 vs 0.25 -> -0.25) follow the requested chord direction.
        r_half = relaxed_muon_supercell(host, (1, 1, 1), (0.25, 0.5, 0.5))
        p_pos = relaxed_muon_supercell(host, (1, 1, 1), (0.75, 0.5, 0.5))
        mid_pos = idpp_intermediate_structure(
            r_half, p_pos, start_fractional=(0.25, 0.5, 0.5), end_fractional=(0.75, 0.5, 0.5)
        )
        mid_neg = idpp_intermediate_structure(
            r_half, p_pos, start_fractional=(0.25, 0.5, 0.5), end_fractional=(-0.25, 0.5, 0.5)
        )
        assert mid_pos.fractional_positions[-1][0] == pytest.approx(0.5, abs=0.1)
        assert mid_neg.fractional_positions[-1][0] == pytest.approx(0.0, abs=0.1)

    def test_enumerate_ts_candidates_aligns_permuted_host_atoms_when_endpoints_already_aligned(
        self,
    ) -> None:
        # Orthorhombic (2, 1, 1) supercell exercises host-atom permutation and non-trailing
        # muon indexing without the 384-operation cubic 2x2x2 symmetry overhead.
        host = Structure(
            label="OrthoCu",
            lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 4.0]],
            species=["Cu"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        reactant = relaxed_muon_supercell(host, (2, 1, 1), (0.25, 0.5, 0.5))
        product = relaxed_muon_supercell(host, (2, 1, 1), (0.75, 0.5, 0.5))
        # Permute the two host atoms and relocate the muon to index 1 while keeping muons on anchors.
        perm = [1, 2, 0]
        shuffled_product = Structure(
            label="shuffled-product",
            lattice_vectors=product.lattice_vectors,
            species=[product.species[i] for i in perm],
            fractional_positions=[product.fractional_positions[i] for i in perm],
        )

        ref_cands = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
        )
        perm_cands = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=shuffled_product,
        )

        assert len(perm_cands) == len(ref_cands)
        assert perm_cands[0].fractional_position == pytest.approx(
            ref_cands[0].fractional_position, abs=1e-9
        )
        assert perm_cands[0].clearance_ang == pytest.approx(ref_cands[0].clearance_ang, abs=1e-9)

    def test_uep_potential_evaluation_uses_memory_bounded_chunks(self) -> None:
        class _SpyUepField(_AnalyticUepField):
            def __init__(self, lattice: np.ndarray, func: Any) -> None:
                super().__init__(lattice, func)
                self.batch_sizes: list[int] = []

            def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                arr = np.asarray(points, dtype=float).reshape(-1, 3)
                self.batch_sizes.append(len(arr))
                return super().potential(arr)

        host = host_structure(
            label="Cube", lattice=5.0, species=("Si",), positions=((0.0, 0.0, 0.0),)
        )
        spy: Any = _SpyUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: (r[0] - 2.5) ** 2 + (r[1] - 2.5) ** 2 + (r[2] - 2.5) ** 2,
        )
        mirror_y = (np.diag([1.0, -1.0, 1.0]), np.zeros(3))
        locus_2d = project_to_symmetry_locus((0.5, 0.5, 0.5), [mirror_y], host.lattice_vectors)
        assert locus_2d is not None

        snap_locus_to_uep_optimum(
            locus_2d, host, spy, start_fractional=(0.5, 0.25, 0.5), end_fractional=(0.5, 0.75, 0.5)
        )
        hop_uep_profile(spy, (0.5, 0.25, 0.5), (0.5, 0.75, 0.5), n_points=51)

        assert spy.batch_sizes
        assert max(spy.batch_sizes) <= 8


class TestEnergyBarriersSeededIntermediatesAndLocusSnapping:
    def test_seeded_intermediate_enforces_muon_spin_match_on_relaxed_ts(self) -> None:
        # Non-magnetic host with spin-seeded muonium (+1.0 on reactant, -1.0 on relaxed TS):
        # muonium must refuse opposite-spin muonium; a positive muon
        # flips it globally so the returned intermediate carries +1.0.
        host = host_structure(
            label="Si", lattice=5.0, species=("Si",), positions=((0.0, 0.0, 0.0),)
        )
        reactant = Structure(
            label="R",
            lattice_vectors=host.lattice_vectors,
            species=["Si", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.5, 0.5]],
            properties={"atomic_spins": [0.0, 1.0]},
        )
        product = Structure(
            label="P",
            lattice_vectors=host.lattice_vectors,
            species=["Si", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.75, 0.5, 0.5]],
            properties={"atomic_spins": [0.0, 1.0]},
        )
        opposite_ts = Structure(
            label="TS-opposite-muon-spin",
            lattice_vectors=host.lattice_vectors,
            species=["Si", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            properties={"atomic_spins": [0.0, -1.0]},
        )

        with pytest.raises(EnergyBarrierError, match="spin order is incompatible"):
            seeded_intermediate_structure(
                reactant,
                product,
                ts_fractional=(0.5, 0.5, 0.5),
                relaxed_ts_structure=opposite_ts,
                pristine_structure=host,
                charge_state=MUONIUM_CHARGE_STATE,
            )

        flipped = seeded_intermediate_structure(
            reactant,
            product,
            ts_fractional=(0.5, 0.5, 0.5),
            relaxed_ts_structure=opposite_ts,
            pristine_structure=host,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )
        assert flipped.properties["atomic_spins"] == pytest.approx([0.0, 1.0], abs=1e-12)

        # In a magnetic host where host spins already match (+2, -2) but muon spin is opposite (-1 vs +1),
        # no global spin transformation can match both host and muon -> rejected even for a positive muon!
        afm_reactant = Structure(
            label="AFM-R",
            lattice_vectors=host.lattice_vectors,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.25, 0.5, 0.25]],
            properties={"atomic_spins": [2.0, -2.0, 1.0]},
        )
        afm_product = Structure(
            label="AFM-P",
            lattice_vectors=host.lattice_vectors,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.75, 0.5, 0.25]],
            properties={"atomic_spins": [2.0, -2.0, 1.0]},
        )
        afm_bad_mu_ts = Structure(
            label="AFM-TS-bad-muon",
            lattice_vectors=host.lattice_vectors,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.25]],
            properties={"atomic_spins": [2.0, -2.0, -1.0]},
        )
        with pytest.raises(EnergyBarrierError, match="spin order is incompatible"):
            seeded_intermediate_structure(
                afm_reactant,
                afm_product,
                ts_fractional=(0.5, 0.5, 0.25),
                relaxed_ts_structure=afm_bad_mu_ts,
                charge_state=POSITIVE_MUON_CHARGE_STATE,
            )

    def test_evaluate_locus_position_anchors_boundary_crossing_hop(self) -> None:
        host = host_structure(
            label="Cube", lattice=5.0, species=("Si",), positions=((0.0, 0.0, 0.0),)
        )
        mirror_x = (np.diag([-1.0, 1.0, 1.0]), np.zeros(3))
        # Locus anchored at x = 0.0 for a hop crossing x = 0 from 0.9 to 0.1 (unwrapped 0.9 -> 1.1).
        locus = project_to_symmetry_locus((0.0, 0.5, 0.5), [mirror_x], host.lattice_vectors)
        assert locus is not None

        evaluation = evaluate_locus_position(
            locus,
            (0.0, 0.0),
            host,
            start_fractional=(0.9, 0.5, 0.5),
            end_fractional=(0.1, 0.5, 0.5),
        )

        assert evaluation.reaction_coordinate == pytest.approx(0.5, abs=1e-12)
        assert evaluation.lateral_offset_ang == pytest.approx(0.0, abs=1e-12)
        assert evaluation.unwrapped_fractional_position == pytest.approx((1.0, 0.5, 0.5), abs=1e-12)

    def test_snap_locus_to_uep_optimum_honours_explicit_bounds_and_strict_min_clearance(
        self,
    ) -> None:
        # Host atom at (2.5, 2.5, 2.5) (cell centre) inside a 10 A cubic box.
        host = host_structure(
            label="BigCube", lattice=10.0, species=("Si",), positions=((0.25, 0.25, 0.25),)
        )
        # 2D longitudinal mirror plane x = 2.5, basis = (e_y, e_z) anchored at (2.5, 2.5, 2.5).
        locus_2d = SymmetryLocus(
            dimension=2,
            fractional_position=(0.25, 0.25, 0.25),
            cartesian_position_ang=(2.5, 2.5, 2.5),
            distance_ang=0.0,
            basis_cartesian=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0]]),
            operation_count=1,
        )
        # Saddle located at (2.5, 6.0, 5.5) -> locus coords u = (3.5, 3.0), far outside default radius!
        saddle_field: Any = _AnalyticUepField(
            np.diag([10.0, 10.0, 10.0]),
            lambda r: -((r[1] - 6.0) ** 2) + (r[2] - 5.5) ** 2,
        )
        snapped_box = snap_locus_to_uep_optimum(
            locus_2d,
            host,
            saddle_field,
            start_fractional=(0.25, 0.2, 0.25),
            end_fractional=(0.25, 0.8, 0.25),
            bounds_ang=((2.5, 4.5), (2.0, 4.0)),
            mode="saddle",
            min_clearance_ang=0.5,
        )
        assert 2.5 - 1e-6 <= snapped_box.coordinates_ang[0] <= 4.5 + 1e-6
        assert 2.0 - 1e-6 <= snapped_box.coordinates_ang[1] <= 4.0 + 1e-6
        assert snapped_box.cartesian_position_ang == pytest.approx((2.5, 6.0, 5.5), abs=0.15)
        assert snapped_box.clearance_ang >= 0.5

        # Strict min_clearance_ang: even when unconstrained minimum sits on the host atom (2.5, 2.5, 2.5),
        # minimum mode stays outside min_clearance_ang = 1.0 A.
        min_on_atom_field: Any = _AnalyticUepField(
            np.diag([10.0, 10.0, 10.0]),
            lambda r: (r[0] - 2.5) ** 2 + (r[1] - 2.5) ** 2 + (r[2] - 2.5) ** 2,
        )
        snapped_min = snap_locus_to_uep_optimum(
            locus_2d,
            host,
            min_on_atom_field,
            bounds_ang=((-2.0, 2.0), (-2.0, 2.0)),
            mode="minimum",
            min_clearance_ang=1.0,
        )
        assert snapped_min.clearance_ang >= 1.0 - 1e-9

        # Impossible min_clearance_ang raises cleanly in saddle, minimum, 1D, and 0D modes (never
        # reinstates rejected low-clearance points or an untested anchor outside bounds).
        with pytest.raises(EnergyBarrierError, match="minimum host clearance"):
            snap_locus_to_uep_optimum(
                locus_2d,
                host,
                saddle_field,
                start_fractional=(0.25, 0.2, 0.25),
                end_fractional=(0.25, 0.8, 0.25),
                bounds_ang=((2.5, 4.5), (2.0, 4.0)),
                mode="saddle",
                min_clearance_ang=20.0,
            )
        with pytest.raises(EnergyBarrierError, match="minimum host clearance"):
            snap_locus_to_uep_optimum(
                locus_2d,
                host,
                min_on_atom_field,
                bounds_ang=((-0.2, 0.2), (-0.2, 0.2)),
                mode="minimum",
                min_clearance_ang=1.0,
            )
        locus_1d = SymmetryLocus(
            dimension=1,
            fractional_position=(0.25, 0.25, 0.25),
            cartesian_position_ang=(2.5, 2.5, 2.5),
            distance_ang=0.0,
            basis_cartesian=np.array([[0.0, 1.0, 0.0]]),
            constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            operation_count=1,
        )
        with pytest.raises(EnergyBarrierError, match="minimum host clearance"):
            snap_locus_to_uep_optimum(
                locus_1d,
                host,
                min_on_atom_field,
                bounds_ang=((-0.2, 0.2),),
                mode="minimum",
                min_clearance_ang=1.0,
            )

    def test_enumerate_ts_candidates_sorts_occupied_idpp_fallback_below_unoccupied_seeds(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Host atom sits right at the high-symmetry (0D, 3-constraint) midpoint (0.5, 0.5, 0.5)
        # of the hop (0.25, 0.5, 0.5) -> (0.75, 0.5, 0.5). Force IDPP to fall back to that occupied
        # midpoint and verify every unoccupied candidate ranks strictly ahead of it.
        host = host_structure(
            label="ObstacleCube",
            lattice=4.0,
            species=("Cu",),
            positions=((0.5, 0.5, 0.5),),
        )
        reactant = relaxed_muon_supercell(host, (1, 1, 1), (0.25, 0.5, 0.5))
        product = relaxed_muon_supercell(host, (1, 1, 1), (0.75, 0.5, 0.5))

        def _boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("force occupied linear midpoint fallback")

        monkeypatch.setattr(eb, "_idpp_central_image", _boom)

        candidates = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
            occupancy_tolerance_ang=0.05,
        )

        # The occupied fallback ranks last with every candidate under the clearance floor.
        floor = eb.TS_CANDIDATE_CLEARANCE_FLOOR_ANG
        assert len(candidates) >= 2
        assert candidates[0].clearance_ang >= floor
        occupied_indices = [idx for idx, c in enumerate(candidates) if c.clearance_ang <= 0.05]
        clear_indices = [idx for idx, c in enumerate(candidates) if c.clearance_ang >= floor]
        assert clear_indices
        assert occupied_indices
        assert max(clear_indices) < min(occupied_indices)

    def test_idpp_intermediate_preserves_unwrapped_endpoint_coordinates_without_overrides(
        self,
    ) -> None:
        host = host_structure(
            label="Cu", lattice=4.0, species=("Cu",), positions=((0.0, 0.0, 0.0),)
        )
        reactant = Structure(
            label="R-unwrapped",
            lattice_vectors=host.lattice_vectors,
            species=["Cu", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.5, 0.5]],
        )
        product = Structure(
            label="P-unwrapped",
            lattice_vectors=host.lattice_vectors,
            species=["Cu", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [2.25, 0.5, 0.5]],
        )

        implicit_mid = idpp_intermediate_structure(reactant, product)
        explicit_mid = idpp_intermediate_structure(
            reactant,
            product,
            start_fractional=(0.25, 0.5, 0.5),
            end_fractional=(2.25, 0.5, 0.5),
        )

        assert implicit_mid.fractional_positions[-1][0] == pytest.approx(1.25, abs=0.1)
        assert implicit_mid.fractional_positions[-1] == pytest.approx(
            explicit_mid.fractional_positions[-1], abs=1e-9
        )

        candidates = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
        )
        assert candidates
        assert candidates[0].path_length_ang == pytest.approx(8.0, abs=0.2)
        assert candidates[0].end_fractional == pytest.approx((2.25, 0.5, 0.5), abs=1e-9)

    def test_oblique_cell_zero_face_coordinates_still_take_minimum_image_hop(self) -> None:
        lattice = [[3.8, 0.2, 0.0], [1.0, 4.0, 0.2], [0.3, 1.0, 4.0]]
        host = host_structure(
            label="Oblique",
            lattice=lattice,
            species=("Si",),
            positions=((0.5, 0.5, 0.5),),
        )
        reactant = Structure(
            label="Oblique-R",
            lattice_vectors=lattice,
            species=["Si", "H:mu"],
            fractional_positions=[[0.5, 0.5, 0.5], [0.0, 0.1, 0.3]],
        )
        product = Structure(
            label="Oblique-P",
            lattice_vectors=lattice,
            species=["Si", "H:mu"],
            fractional_positions=[[0.5, 0.5, 0.5], [0.0, 0.9, 0.3]],
        )

        # Short periodic hop is dy = -0.2 across y = 0 (length ~0.83 A), NOT dy = +0.8 (~3.3 A).
        short_len = float(np.linalg.norm(np.array([0.0, -0.2, 0.0]) @ np.asarray(lattice)))
        mid = idpp_intermediate_structure(reactant, product)
        mid_muon = np.asarray(mid.fractional_positions[-1], dtype=float)
        assert (
            nearest_image_distance(mid_muon, np.array([0.0, 0.0, 0.3]), np.asarray(lattice)) < 0.3
        )

        candidates = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
        )
        assert candidates
        assert candidates[0].path_length_ang == pytest.approx(short_len, abs=0.05)
        assert candidates[0].end_fractional == pytest.approx((0.0, -0.1, 0.3), abs=1e-9)

    @pytest.mark.parametrize(
        "spin_style",
        ["initial_magnetic_moments", "magnetic_structure_x"],
        ids=["initial_magnetic_moments", "magnetic_structure_x"],
    )
    def test_energy_barriers_recognizes_initial_moments_and_collinear_magnetic_structure(
        self,
        spin_style: str,
    ) -> None:
        base = cof2_host()
        if spin_style == "initial_magnetic_moments":
            host_props: dict[str, Any] = {
                "initial_magnetic_moments": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0]
            }
            r_props: dict[str, Any] = {
                "initial_magnetic_moments": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            }
            ts_bad_props: dict[str, Any] = {
                "initial_magnetic_moments": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, -1.0]
            }
        else:
            host_props = {
                "magnetic_structure": {
                    "moments": [
                        {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                        {"atom_index": 1, "vector": [-3.0, 0.0, 0.0]},
                    ]
                }
            }
            r_props = {
                "magnetic_structure": {
                    "moments": [
                        {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                        {"atom_index": 1, "vector": [-3.0, 0.0, 0.0]},
                        {"atom_index": 6, "vector": [1.0, 0.0, 0.0]},
                    ]
                }
            }
            ts_bad_props = {
                "magnetic_structure": {
                    "moments": [
                        {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                        {"atom_index": 1, "vector": [-3.0, 0.0, 0.0]},
                        {"atom_index": 6, "vector": [-1.0, 0.0, 0.0]},
                    ]
                }
            }

        mag_host = Structure(
            label=f"CoF2-{spin_style}",
            lattice_vectors=base.lattice_vectors,
            species=list(base.species),
            fractional_positions=[list(row) for row in base.fractional_positions],
            properties=host_props,
        )

        # On a 2x2x1 stripe-AFM host storing spins only via the tested metadata style,
        # C4 breaks stripe order, so the spins lower the hop symmetry.
        stripe_base = host_structure(
            label="StripeFe",
            lattice=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 3.0]],
            species=("Fe", "Fe", "Fe", "Fe"),
            positions=((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.5, 0.5, 0.0)),
        )
        stripe_props: dict[str, Any] = (
            {"initial_magnetic_moments": [3.0, -3.0, 3.0, -3.0]}
            if spin_style == "initial_magnetic_moments"
            else {
                "magnetic_structure": {
                    "moments": [
                        {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                        {"atom_index": 1, "vector": [-3.0, 0.0, 0.0]},
                        {"atom_index": 2, "vector": [3.0, 0.0, 0.0]},
                        {"atom_index": 3, "vector": [-3.0, 0.0, 0.0]},
                    ]
                }
            }
        )
        stripe_host = Structure(
            label=f"StripeFe-{spin_style}",
            lattice_vectors=stripe_base.lattice_vectors,
            species=list(stripe_base.species),
            fractional_positions=[list(row) for row in stripe_base.fractional_positions],
            properties=stripe_props,
        )
        stripe_reactant = Structure(
            label="StripeFe-R",
            lattice_vectors=stripe_base.lattice_vectors,
            species=[*stripe_base.species, "H:mu"],
            fractional_positions=[*stripe_base.fractional_positions, [0.25, 0.25, 0.5]],
        )
        assert (
            eb.hop_symmetry_operations(stripe_host, stripe_reactant).lowers_crystal_symmetry is True
        )

        reactant = Structure(
            label="CoF2-R",
            lattice_vectors=base.lattice_vectors,
            species=[*base.species, "H:mu"],
            fractional_positions=[*base.fractional_positions, [0.5, 0.0, 0.0]],
            properties=r_props,
        )
        # Under muonium on CoF2, sublattice-swapping operations are excluded (8 vs 16).
        cof2_super = eb._pristine_supercell(
            mag_host, _structure_to_atoms(reactant, require_muon=True)
        )
        ops_free = eb._hop_symmetry(
            cof2_super, symprec=1e-3, charge_state=POSITIVE_MUON_CHARGE_STATE
        )
        ops_fixed = eb._hop_symmetry(cof2_super, symprec=1e-3, charge_state=MUONIUM_CHARGE_STATE)
        assert ops_free is not None and ops_fixed is not None
        assert len(ops_free.rotations) == 16
        assert len(ops_fixed.rotations) == 8
        product = Structure(
            label="CoF2-P",
            lattice_vectors=base.lattice_vectors,
            species=[*base.species, "H:mu"],
            fractional_positions=[*base.fractional_positions, [0.5, 0.0, 0.5]],
            properties=r_props,
        )
        bad_ts = Structure(
            label="CoF2-TS-bad-muon",
            lattice_vectors=base.lattice_vectors,
            species=[*base.species, "H:mu"],
            fractional_positions=[*base.fractional_positions, [0.5, 0.0, 0.25]],
            properties=ts_bad_props,
        )

        # prepare_transition_state_structures honours spin metadata from all collinear sources:
        # keeping sublattice (0.5, 0, 0) -> (0, 0.5, 0) via mirror x<->y succeeds and carries
        # atomic_spins, whereas mapping (0.5, 0, 0) -> (0.5, 0, 0.5) requires a sublattice-swapping
        # t_z = 1/2 operation and is rejected for muonium (allowed when False).
        prepared = prepare_transition_state_structures(
            pristine_structure=mag_host,
            reactant_structure=reactant,
            product_structure=reactant,
            reactant_anchor_fractional=(0.5, 0.0, 0.0),
            product_anchor_fractional=(0.0, 0.5, 0.0),
            charge_state=MUONIUM_CHARGE_STATE,
        )
        assert prepared.reactant.properties["atomic_spins"] == pytest.approx(
            [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        )
        assert prepared.product.properties["atomic_spins"] == pytest.approx(
            [3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        )
        with pytest.raises(EnergyBarrierError, match="spin-flipping operation"):
            prepare_transition_state_structures(
                pristine_structure=mag_host,
                reactant_structure=reactant,
                product_structure=reactant,
                reactant_anchor_fractional=(0.5, 0.0, 0.0),
                product_anchor_fractional=(0.5, 0.0, 0.5),
                charge_state=MUONIUM_CHARGE_STATE,
            )
        allowed_flip = prepare_transition_state_structures(
            pristine_structure=mag_host,
            reactant_structure=reactant,
            product_structure=reactant,
            reactant_anchor_fractional=(0.5, 0.0, 0.0),
            product_anchor_fractional=(0.5, 0.0, 0.5),
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )
        assert allowed_flip.product.properties["atomic_spins"] == pytest.approx(
            [-3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        )

        # seeded_intermediate_structure catches opposite muon spin even when stored outside atomic_spins.
        with pytest.raises(EnergyBarrierError, match="spin order is incompatible"):
            seeded_intermediate_structure(
                reactant,
                product,
                ts_fractional=(0.5, 0.0, 0.25),
                relaxed_ts_structure=bad_ts,
                pristine_structure=mag_host,
                charge_state=MUONIUM_CHARGE_STATE,
            )

    @pytest.mark.parametrize("charge_state", [MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE])
    def test_seeded_intermediate_rejects_nonzero_ts_host_spins_against_explicit_zero_reactant(
        self,
        charge_state: str,
    ) -> None:
        host = host_structure(
            label="Fe2",
            lattice=5.0,
            species=("Fe", "Fe"),
            positions=((0.0, 0.0, 0.0), (0.0, 0.0, 0.5)),
        )
        reactant = Structure(
            label="ZeroHost-R",
            lattice_vectors=host.lattice_vectors,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.25, 0.5, 0.25]],
            properties={"atomic_spins": [0.0, 0.0, 1.0]},
        )
        product = Structure(
            label="ZeroHost-P",
            lattice_vectors=host.lattice_vectors,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.75, 0.5, 0.25]],
            properties={"atomic_spins": [0.0, 0.0, 1.0]},
        )
        magnetic_ts = Structure(
            label="MagHost-TS",
            lattice_vectors=host.lattice_vectors,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.25]],
            properties={"atomic_spins": [3.0, -3.0, 1.0]},
        )

        with pytest.raises(EnergyBarrierError, match="spin order is incompatible"):
            seeded_intermediate_structure(
                reactant,
                product,
                ts_fractional=(0.5, 0.5, 0.25),
                relaxed_ts_structure=magnetic_ts,
                charge_state=charge_state,
            )

    def test_snap_locus_to_max_clearance_rejects_loci_outside_corridor_and_invalid_bounds(
        self,
    ) -> None:
        host = host_structure(
            label="Box10", lattice=10.0, species=("Si",), positions=((0.0, 0.0, 0.0),)
        )
        start = (0.25, 0.5, 0.5)
        end = (0.75, 0.5, 0.5)

        locus_0d = SymmetryLocus(
            dimension=0,
            fractional_position=(0.5, 0.0, 0.0),
            cartesian_position_ang=(5.0, 0.0, 0.0),
            distance_ang=0.0,
            basis_cartesian=np.zeros((0, 3), dtype=float),
            constraint_normals_cartesian=np.eye(3, dtype=float),
            operation_count=1,
        )
        locus_1d = SymmetryLocus(
            dimension=1,
            fractional_position=(0.5, 0.0, 0.0),
            cartesian_position_ang=(5.0, 0.0, 0.0),
            distance_ang=0.0,
            basis_cartesian=np.array([[1.0, 0.0, 0.0]]),
            constraint_normals_cartesian=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            operation_count=1,
        )
        locus_2d = SymmetryLocus(
            dimension=2,
            fractional_position=(0.5, 0.5, 0.0),
            cartesian_position_ang=(5.0, 5.0, 0.0),
            distance_ang=0.0,
            basis_cartesian=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            constraint_normals_cartesian=np.array([[0.0, 0.0, 1.0]]),
            operation_count=1,
        )

        for locus in (locus_0d, locus_1d, locus_2d):
            with pytest.raises(EnergyBarrierError, match="within the requested search region"):
                snap_locus_to_max_clearance(
                    locus,
                    host,
                    start_fractional=start,
                    end_fractional=end,
                    corridor_radius_ang=1.5,
                )

        with pytest.raises(EnergyBarrierError, match="bound pair"):
            snap_locus_to_max_clearance(locus_1d, host, bounds_ang=((1.0, -1.0),))
        with pytest.raises(EnergyBarrierError, match="bound pair"):
            snap_locus_to_max_clearance(locus_1d, host, bounds_ang=((-1.0, 1.0), (-1.0, 1.0)))

    def test_hop_profiles_preserve_explicit_unwrapped_via_fractional(self) -> None:
        host = host_structure(
            label="Cu", lattice=4.0, species=("Cu",), positions=((0.0, 0.0, 0.0),)
        )
        start = (0.2, 0.5, 0.5)
        end = (2.2, 0.5, 0.5)
        via = (2.0, 0.7, 0.5)
        expected_total_len = float(np.hypot(7.2, 0.8) + np.hypot(0.8, 0.8))

        clr_profile = hop_clearance_profile(host, start, end, via_fractional=via, n_points=201)
        assert clr_profile.distances_ang[-1] == pytest.approx(expected_total_len, abs=1e-12)
        peak_idx = int(np.argmax([pos[1] for pos in clr_profile.fractional_positions]))
        assert clr_profile.fractional_positions[peak_idx] == pytest.approx(via, abs=0.02)
        assert clr_profile.cartesian_positions_ang[peak_idx] == pytest.approx(
            (8.0, 2.8, 2.0), abs=0.08
        )

        field: Any = _AnalyticUepField(np.diag([4.0, 4.0, 4.0]), lambda r: float(r[0] ** 2))
        uep_profile = hop_uep_profile(field, start, end, via_fractional=via, n_points=201)
        assert uep_profile.distances_ang[-1] == pytest.approx(expected_total_len, abs=1e-12)
        uep_peak_idx = int(np.argmax([pos[1] for pos in uep_profile.fractional_positions]))
        assert uep_profile.fractional_positions[uep_peak_idx] == pytest.approx(via, abs=0.02)
        assert uep_profile.cartesian_positions_ang[uep_peak_idx] == pytest.approx(
            (8.0, 2.8, 2.0), abs=0.08
        )

    def test_snap_locus_to_uep_optimum_rejects_invalid_saddle_configurations(self) -> None:
        host = host_structure(
            label="BigCube", lattice=10.0, species=("Si",), positions=((0.0, 0.0, 0.0),)
        )
        field: Any = _AnalyticUepField(
            np.diag([10.0, 10.0, 10.0]),
            lambda r: -((r[1] - 5.0) ** 2) + (r[2] - 5.0) ** 2,
        )
        locus_2d = SymmetryLocus(
            dimension=2,
            fractional_position=(0.5, 0.5, 0.5),
            cartesian_position_ang=(5.0, 5.0, 5.0),
            distance_ang=0.0,
            basis_cartesian=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0]]),
            operation_count=1,
        )
        locus_1d = SymmetryLocus(
            dimension=1,
            fractional_position=(0.5, 0.5, 0.5),
            cartesian_position_ang=(5.0, 5.0, 5.0),
            distance_ang=0.0,
            basis_cartesian=np.array([[0.0, 1.0, 0.0]]),
            constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            operation_count=1,
        )

        # 1. Missing hop endpoints on 2D locus -> raises instead of returning a UEP maximum.
        with pytest.raises(EnergyBarrierError, match="start_fractional and end_fractional"):
            snap_locus_to_uep_optimum(locus_2d, host, field, mode="saddle")

        # 2. Hop perpendicular to the 2D locus (along x, while locus spans y-z) -> raises!
        with pytest.raises(EnergyBarrierError, match="non-orthogonal"):
            snap_locus_to_uep_optimum(
                locus_2d,
                host,
                field,
                start_fractional=(0.25, 0.5, 0.5),
                end_fractional=(0.75, 0.5, 0.5),
                mode="saddle",
            )

        # 3. 1D locus cannot host a 2D saddle -> raises!
        with pytest.raises(EnergyBarrierError, match="2D or 3D locus"):
            snap_locus_to_uep_optimum(
                locus_1d,
                host,
                field,
                start_fractional=(0.5, 0.25, 0.5),
                end_fractional=(0.5, 0.75, 0.5),
                mode="saddle",
            )

        # 4. Unknown mode -> raises!
        with pytest.raises(EnergyBarrierError, match="Unsupported UEP snapping mode"):
            snap_locus_to_uep_optimum(
                locus_2d,
                host,
                field,
                mode="invalid",  # type: ignore[arg-type]
            )

    def test_seeded_intermediate_removes_rigid_host_drift_from_relaxed_ts_without_shifting_undrifted_ts(
        self,
    ) -> None:
        host = host_structure(
            label="Cu", lattice=3.6, species=("Cu",), positions=((0.0, 0.0, 0.0),)
        )
        reactant = relaxed_muon_supercell(host, (2, 2, 2), (0.25, 0.5, 0.5))
        product = relaxed_muon_supercell(host, (2, 2, 2), (0.75, 0.5, 0.5))
        # Supercell fractional target corresponding to unit-cell (0.5, 0.5, 0.5) in a 2x2x2 cell.
        ts_frac_target = (0.25, 0.25, 0.25)
        super_lattice = np.asarray(reactant.lattice_vectors, dtype=float)

        # 1. Symmetrically displaced TS (zero net centroid bias) rigidly drifted by 0.06 A
        # (sub-tolerance) and 0.25 A (> 0.10 A match tolerance): both with and without
        # pristine_structure must recover exact undrifted host + muon coordinates.
        undrifted_sym_ts = relaxed_muon_supercell(
            host,
            (2, 2, 2),
            (0.5, 0.5, 0.5),
            {(0.0, 0.0, 0.0): (0.10, 0.0, 0.0), (1.0, 0.0, 0.0): (-0.10, 0.0, 0.0)},
        )
        ref_seeded = seeded_intermediate_structure(
            reactant,
            product,
            ts_fractional=ts_frac_target,
            relaxed_ts_structure=undrifted_sym_ts,
            pristine_structure=host,
        )
        for drift_ang in (0.06, 0.25):
            drift_super = np.array([drift_ang, 0.3 * drift_ang, -0.2 * drift_ang]) @ np.linalg.inv(
                super_lattice
            )
            drifted_ts = Structure(
                label=f"drifted-ts-{drift_ang}",
                lattice_vectors=undrifted_sym_ts.lattice_vectors,
                species=list(undrifted_sym_ts.species),
                fractional_positions=[
                    list(np.mod(np.asarray(row, dtype=float) + drift_super, 1.0))
                    for row in undrifted_sym_ts.fractional_positions
                ],
                parent_structure_id=host.id,
            )
            for pristine_arg in (host, None):
                seeded = seeded_intermediate_structure(
                    reactant,
                    product,
                    ts_fractional=ts_frac_target,
                    relaxed_ts_structure=drifted_ts,
                    pristine_structure=pristine_arg,
                )
                np.testing.assert_allclose(
                    seeded.fractional_positions, ref_seeded.fractional_positions, atol=1e-11
                )
            # Also works when ts_fractional is omitted (uses drift-removed muon coordinate).
            seeded_no_target = seeded_intermediate_structure(
                reactant,
                product,
                relaxed_ts_structure=drifted_ts,
                pristine_structure=None,
            )
            np.testing.assert_allclose(
                seeded_no_target.fractional_positions, ref_seeded.fractional_positions, atol=1e-11
            )

        # 1b. Symmetry-equivalent (90-deg rotated) TS that is also rigidly drifted by 0.25 A:
        # host drift is removed in the TS's own frame before applying (R, t) onto ts_fractional.
        r_oct = relaxed_muon_supercell(host, (2, 2, 2), (0.5, 0.25, 0.0))
        p_oct = relaxed_muon_supercell(host, (2, 2, 2), (0.5, -0.25, 0.0))
        ts_y_equiv = relaxed_muon_supercell(
            host,
            (2, 2, 2),
            (0.0, 0.5, 0.0),
            {(0.0, 0.0, 0.0): (0.0, -0.08, 0.0), (0.0, 1.0, 0.0): (0.0, 0.08, 0.0)},
        )
        drift_rot = np.array([0.25, -0.10, 0.05]) @ np.linalg.inv(super_lattice)
        ts_y_drifted = Structure(
            label="drifted-rotated-ts",
            lattice_vectors=ts_y_equiv.lattice_vectors,
            species=list(ts_y_equiv.species),
            fractional_positions=[
                list(np.mod(np.asarray(row, dtype=float) + drift_rot, 1.0))
                for row in ts_y_equiv.fractional_positions
            ],
            parent_structure_id=host.id,
        )
        ref_rot = seeded_intermediate_structure(
            r_oct,
            p_oct,
            ts_fractional=(0.25, 0.0, 0.0),
            relaxed_ts_structure=ts_y_equiv,
            pristine_structure=host,
        )
        drifted_rot = seeded_intermediate_structure(
            r_oct,
            p_oct,
            ts_fractional=(0.25, 0.0, 0.0),
            relaxed_ts_structure=ts_y_drifted,
            pristine_structure=host,
        )
        np.testing.assert_allclose(
            drifted_rot.fractional_positions, ref_rot.fractional_positions, atol=1e-11
        )

        # 2. Undrifted TS with a single locally displaced ligand keeps exact 0.0000 A shift on all
        # unperturbed bulk host atoms (median bulk-drift gate leaves undrifted structures untouched).
        asym_ts = relaxed_muon_supercell(
            host,
            (2, 2, 2),
            (0.5, 0.5, 0.5),
            {(0.0, 0.0, 0.0): (0.12, 0.0, 0.0)},
        )
        seeded_asym = seeded_intermediate_structure(
            reactant,
            product,
            ts_fractional=ts_frac_target,
            relaxed_ts_structure=asym_ts,
            pristine_structure=host,
        )
        r_host = np.asarray(reactant.fractional_positions[:-1], dtype=float)
        s_host = np.asarray(seeded_asym.fractional_positions[:-1], dtype=float)
        host_disp_ang = np.linalg.norm((s_host - r_host) @ super_lattice, axis=1)
        assert int(np.count_nonzero(host_disp_ang > 1e-12)) == 1
        assert np.max(host_disp_ang) == pytest.approx(0.12, abs=1e-12)

    def test_cell_face_one_coordinates_unwrap_to_shortest_hop_and_muon_paths_stay_in_unit_interval(
        self,
    ) -> None:
        lattice = [[3.8, 0.2, 0.0], [1.0, 4.0, 0.2], [0.3, 1.0, 4.0]]
        lat_arr = np.asarray(lattice, dtype=float)
        host = host_structure(
            label="ObliqueFace",
            lattice=lattice,
            species=("Si",),
            positions=((0.5, 0.5, 0.5),),
        )
        short_len = float(np.linalg.norm(np.array([0.0, 0.1, 0.0]) @ lat_arr))

        for start_pos, end_pos in (
            ([1.0, 0.1, 0.3], [0.0, 0.2, 0.3]),
            ([1.0 + 1e-16, 0.1, 0.3], [-1e-16, 0.2, 0.3]),
        ):
            reactant = Structure(
                label="Face1-R",
                lattice_vectors=lattice,
                species=["Si", "H:mu"],
                fractional_positions=[[0.5, 0.5, 0.5], start_pos],
            )
            product = Structure(
                label="Face0-P",
                lattice_vectors=lattice,
                species=["Si", "H:mu"],
                fractional_positions=[[0.5, 0.5, 0.5], end_pos],
            )
            mid = idpp_intermediate_structure(reactant, product)
            assert (
                nearest_image_distance(mid.fractional_positions[-1], [0.0, 0.15, 0.3], lat_arr)
                < 0.2
            )
            candidates = enumerate_transition_state_candidates(
                pristine_structure=host,
                reactant_structure=reactant,
                product_structure=product,
            )
            assert candidates
            assert candidates[0].path_length_ang == pytest.approx(short_len, abs=0.05)

        # Explicit short hop 0.8 -> 1.0 and half-cell tie 0.5 -> 1.0 still preserve x = 1.0.
        cubic = np.diag([4.0, 4.0, 4.0])
        s_short, e_short = eb._unwrapped_hop_endpoints((0.8, 0.5, 0.5), (1.0, 0.5, 0.5), cubic)
        assert e_short[0] == pytest.approx(1.0, abs=1e-12)
        assert s_short[0] == pytest.approx(0.8, abs=1e-12)
        s_half, e_half = eb._unwrapped_hop_endpoints((0.5, 0.5, 0.5), (1.0, 0.5, 0.5), cubic)
        assert e_half[0] == pytest.approx(1.0, abs=1e-12)
        assert s_half[0] == pytest.approx(0.5, abs=1e-12)

        # enumerate_distinct_muon_paths wraps tiny negative roundoff to 0.0 (never 1.0).
        cu = host_structure(label="Cu", lattice=4.0, species=("Cu",), positions=((0.0, 0.0, 0.0),))
        r_tiny = Structure(
            label="TinyNeg-R",
            lattice_vectors=cu.lattice_vectors,
            species=["Cu", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [-1e-17, 0.5, 0.5]],
        )
        p_tiny = Structure(
            label="TinyNeg-P",
            lattice_vectors=cu.lattice_vectors,
            species=["Cu", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        )
        paths = enumerate_distinct_muon_paths(
            pristine_structure=cu, reactant_structure=r_tiny, product_structure=p_tiny
        )
        assert paths
        for path in paths:
            assert all(0.0 <= coord < 1.0 for coord in path.start_fractional)
            assert all(0.0 <= coord < 1.0 for coord in path.end_fractional)

    def test_snap_locus_to_uep_optimum_saddle_refines_2d_and_3d_saddles_below_coarse_grid_error(
        self,
    ) -> None:
        host = host_structure(
            label="BigCube", lattice=10.0, species=("Si",), positions=((0.0, 0.0, 0.0),)
        )

        # 2D off-grid quadratic saddle at (5.0, 5.137, 4.623) over a +-2.0 A search window
        # (coarse transverse step 0.286 A -> zoomed refinement error < 0.04 A).
        locus_2d = SymmetryLocus(
            dimension=2,
            fractional_position=(0.5, 0.5, 0.5),
            cartesian_position_ang=(5.0, 5.0, 5.0),
            distance_ang=0.0,
            basis_cartesian=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            constraint_normals_cartesian=np.array([[1.0, 0.0, 0.0]]),
            operation_count=1,
        )
        field_2d: Any = _AnalyticUepField(
            np.diag([10.0, 10.0, 10.0]),
            lambda r: -((r[1] - 5.137) ** 2) + (r[2] - 4.623) ** 2,
        )
        snapped_2d = snap_locus_to_uep_optimum(
            locus_2d,
            host,
            field_2d,
            start_fractional=(0.5, 0.25, 0.5),
            end_fractional=(0.5, 0.75, 0.5),
            bounds_ang=((-2.0, 2.0), (-2.0, 2.0)),
            mode="saddle",
            min_clearance_ang=0.5,
        )
        assert (
            np.linalg.norm(
                np.asarray(snapped_2d.cartesian_position_ang) - np.array([5.0, 5.137, 4.623])
            )
            < 0.04
        )

        # 3D off-grid quadratic saddle at (5.11, 4.63, 5.29) over +-2.0 A corridor
        # (coarse transverse step 0.667 A -> zoomed refinement error < 0.08 A).
        locus_3d = SymmetryLocus(
            dimension=3,
            fractional_position=(0.5, 0.5, 0.5),
            cartesian_position_ang=(5.0, 5.0, 5.0),
            distance_ang=0.0,
            basis_cartesian=np.eye(3, dtype=float),
            constraint_normals_cartesian=np.zeros((0, 3), dtype=float),
            operation_count=0,
        )
        field_3d: Any = _AnalyticUepField(
            np.diag([10.0, 10.0, 10.0]),
            lambda r: -((r[0] - 5.11) ** 2) + (r[1] - 4.63) ** 2 + (r[2] - 5.29) ** 2,
        )
        snapped_3d = snap_locus_to_uep_optimum(
            locus_3d,
            host,
            field_3d,
            start_fractional=(0.25, 0.5, 0.5),
            end_fractional=(0.75, 0.5, 0.5),
            corridor_radius_ang=2.0,
            mode="saddle",
            min_clearance_ang=0.5,
        )
        assert (
            np.linalg.norm(
                np.asarray(snapped_3d.cartesian_position_ang) - np.array([5.11, 4.63, 5.29])
            )
            < 0.08
        )


def _images_near_path_by_brute_force(fractional, lattice, path, radius, reach=4):
    """Every (atom, translation) within ``radius`` of the polyline, searched cell by cell."""

    lattice = np.asarray(lattice, dtype=float)
    path = np.asarray(path, dtype=float)
    found = []
    shifts = range(-reach, reach + 1)
    for index, position in enumerate(np.asarray(fractional, dtype=float)):
        for shift in ((i, j, k) for i in shifts for j in shifts for k in shifts):
            point = (position + shift) @ lattice
            if len(path) == 1:
                distance = float(np.linalg.norm(point - path[0]))
            else:
                distance = min(
                    float(
                        np.linalg.norm(
                            point
                            - (
                                a
                                + np.clip(
                                    (point - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-24),
                                    0.0,
                                    1.0,
                                )
                                * (b - a)
                            )
                        )
                    )
                    for a, b in zip(path[:-1], path[1:])
                )
            if distance <= radius + 1e-9:
                found.append((index, shift))
    return sorted(found)


class TestEnergyBarriersSymmetryImagesAndPeriodicTracks:
    def test_corridor_wyckoff_discovery_finds_primitive_cm_mirror_for_midcell_seeds(self) -> None:
        # Primitive monoclinic Cm (#8) lattice where the sole mirror has proportional 2:1 rows
        # in (R - I): R = [[1, 1, 0], [0, -1, 0], [0, 0, 1]]. Legacy single-branch rounding drops
        # seeds with 0.25 < f2 < 0.75, whereas project_to_symmetry_locus discovers the 2a mirror.
        a_c, b_c, c_c, beta = 6.0, 6.0, 5.0, np.deg2rad(105.0)
        prim_lattice = [
            [a_c, 0.0, 0.0],
            [0.5 * a_c, 0.5 * b_c, 0.0],
            [c_c * float(np.cos(beta)), 0.0, c_c * float(np.sin(beta))],
        ]
        cm_host = host_structure(
            label="PrimitiveCm",
            lattice=prim_lattice,
            species=("Si", "O"),
            positions=((0.0, 0.0, 0.0), (0.35, 0.0, 0.40)),
        )
        ops = symmetry_operations(spglib_cell(cm_host), symprec=1e-3)
        assert ops is not None and len(ops[0]) == 2
        mirror_rot, mirror_trans = next(
            (r, t) for r, t in zip(*ops, strict=True) if not np.allclose(r, np.eye(3), atol=1e-6)
        )
        np.testing.assert_allclose(
            mirror_rot, [[1.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-9
        )

        # Hop whose midpoint sits at f = (0.30, 0.40, 0.50): 0.25 < f2 < 0.75 (where legacy
        # single-branch rounding fails and returns []), yet within 1.5 A of the 2a mirror f2 = 0.
        lat_arr = np.asarray(prim_lattice, dtype=float)
        f_start = np.array([0.28, 0.38, 0.30])
        f_end = np.array([0.32, 0.42, 0.70])
        pts = eb._corridor_special_wyckoff_points(
            cm_host,
            np.eye(3, dtype=float),
            lat_arr,
            f_start,
            f_end,
            f_start @ lat_arr,
            f_end @ lat_arr,
            corridor_radius_ang=2.0,
            occupancy_tolerance_ang=0.05,
            symprec=1e-3,
        )
        assert pts, "Expected primitive Cm mirror 2a points inside the corridor"
        for pt in pts:
            img = mirror_rot @ np.asarray(pt, dtype=float) + mirror_trans
            assert nearest_image_distance(img, pt, lat_arr) < 1e-6

    def test_nearest_symmetry_image_respects_pristine_cell_and_collinear_spins(self) -> None:
        """nearest_symmetry_image must use the pristine supercell and collinear spin rules."""

        from mufinder.science.energy_barriers import nearest_symmetry_image

        # Two-atom BCC-like cell where translation by (0.5, 0.5, 0.5) maps atom 0 onto atom 1.
        afm_host = Structure(
            label="afm-host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Fe", "Fe"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            properties={"atomic_spins": [3.0, -3.0]},
        )
        # Distorted relaxed cell: moving atom 1 off (0.5, 0.5, 0.5) would destroy BCC symmetry
        # if symmetry were computed on target_cell_structure instead of pristine_structure.
        distorted_cell = Structure(
            label="relaxed-distorted",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.94, 0.96, 0.02], [0.56, 0.54, 0.48], [0.10, 0.15, 0.20]],
        )
        seed = (0.10, 0.15, 0.20)
        flipped_target = (0.60, 0.65, 0.70)

        # Positive muon (a positive muon): global spin flip (+3 <-> -3) IS allowed,
        # and using the pristine host recovers the exact image despite distortions in target_cell_structure.
        pos_mu_plus, _rot_plus = nearest_symmetry_image(
            afm_host,
            distorted_cell,
            seed,
            flipped_target,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )
        np.testing.assert_allclose(pos_mu_plus, flipped_target, atol=1e-6)

        # Muonium (muonium): global spin flip is FORBIDDEN, so the (0.5, 0.5, 0.5)
        # sublattice-swapping translation must NOT map seed onto flipped_target.
        pos_muonium, _rot_muonium = nearest_symmetry_image(
            afm_host,
            distorted_cell,
            seed,
            flipped_target,
            charge_state=MUONIUM_CHARGE_STATE,
        )
        assert not np.allclose(pos_muonium, flipped_target, atol=1e-3)

        # Ferrimagnetic spins [+5, +1]: neither spin-preserving nor global-flip operations can swap
        # the two sublattices, so even positive muon must reject the (0.5, 0.5, 0.5) mapping.
        ferri_host = Structure(
            label="ferri-host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Fe", "Fe"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            properties={"atomic_spins": [5.0, 1.0]},
        )
        pos_ferri, _rot_ferri = nearest_symmetry_image(
            ferri_host,
            distorted_cell,
            seed,
            flipped_target,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )
        assert not np.allclose(pos_ferri, flipped_target, atol=1e-3)

    def test_nearest_symmetry_image_prefers_pure_translation_on_distance_tie(self) -> None:
        """When a pure subcell translation ties a rotation/reflection at dist == 0, keep R == I."""

        from mufinder.science.energy_barriers import nearest_symmetry_image

        host = Structure(
            label="cubic-host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Cu"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        supercell = Structure(
            label="cubic-2x1x1",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Cu", "Cu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        )
        # Seed at (0.25, 0.5, 0.5) and target at (0.75, 0.5, 0.5) are related by BOTH
        # pure subcell translation (+0.5, 0, 0) AND inversion (-x, -y, -z) + (1, 1, 1),
        # reflections, 180° rotations, etc. Tie-breaking must return R == I!
        pos, rot = nearest_symmetry_image(
            host,
            supercell,
            (0.25, 0.5, 0.5),
            (0.75, 0.5, 0.5),
        )
        np.testing.assert_allclose(pos, (0.75, 0.5, 0.5), atol=1e-6)
        np.testing.assert_allclose(rot, np.eye(3), atol=1e-6)

    def test_unwrapped_track_follows_the_nearest_image_by_the_lattice_metric(self) -> None:
        from mufinder.science.energy_barriers import unwrapped_track
        from mufinder.science.lattice import nearest_image_delta

        # A strongly sheared cell: rounding each fractional component on its own picks a
        # farther image than the lattice metric does.
        lattice = [[5.0, 0.0, 0.0], [4.6, 2.0, 0.0], [0.0, 0.0, 5.0]]
        positions = [[0.9, 0.1, 0.5], [0.4, 0.55, 0.5], [0.95, 0.05, 0.5]]

        track = unwrapped_track(positions, lattice)

        assert track[0] == positions[0]
        metric = np.asarray(lattice, dtype=float)
        for previous, current, raw in zip(track, track[1:], positions[1:], strict=False):
            step = np.subtract(current, previous)
            expected = nearest_image_delta(raw, previous, lattice)
            assert np.allclose(step, expected)
            # The same site: a whole number of cells from where the image holds it.
            assert np.allclose(np.subtract(current, raw), np.round(np.subtract(current, raw)))
            naive = np.subtract(raw, previous)
            naive -= np.round(naive)
            assert np.linalg.norm(step @ metric) <= np.linalg.norm(naive @ metric) + 1e-9
        # At least one step is shorter than per-component rounding would give.
        naive_steps = [
            np.subtract(b, a) - np.round(np.subtract(b, a))
            for a, b in zip(positions, positions[1:])
        ]
        assert any(
            np.linalg.norm(np.subtract(b, a) @ metric) < np.linalg.norm(n @ metric) - 1e-6
            for a, b, n in zip(track, track[1:], naive_steps)
        )

    def test_unwrapped_track_crosses_a_cell_boundary_without_jumping(self) -> None:
        from mufinder.science.energy_barriers import unwrapped_track

        lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]

        track = unwrapped_track([[0.9, 0.5, 0.5], [0.95, 0.5, 0.5], [0.05, 0.5, 0.5]], lattice)

        assert np.allclose(track, [[0.9, 0.5, 0.5], [0.95, 0.5, 0.5], [1.05, 0.5, 0.5]])
        assert unwrapped_track([], lattice) == []

    def test_periodic_images_near_path_follows_a_hop_across_the_cell_boundary(self) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        lattice = np.diag([5.0, 5.0, 5.0])
        # The hop runs from x = 4.5 Å out of the cell to x = 5.5 Å; the atom inside the
        # cell at x = 0.25 Å is near the hop only as its image in the next cell.
        fractional = [[0.05, 0.5, 0.5], [0.5, 0.5, 0.5]]
        path = [[4.5, 2.5, 2.5], [5.5, 2.5, 2.5]]

        images = periodic_images_near_path(fractional, lattice, path, 1.0)

        assert images == [(0, (1, 0, 0))]
        assert images == _images_near_path_by_brute_force(fractional, lattice, path, 1.0)

    def test_periodic_images_near_path_in_a_triclinic_cell_matches_a_brute_force_search(
        self,
    ) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        lattice = np.array([[4.0, 0.0, 0.0], [2.9, 3.1, 0.0], [1.2, -0.8, 3.6]])
        rng = np.random.default_rng(7)
        fractional = rng.uniform(-0.1, 1.1, size=(12, 3))
        # Through a saddle, so the path is two segments, ending outside the cell.
        path = np.array([[0.2, 0.1, 0.3], [2.6, 1.9, 1.4], [5.1, 2.2, 3.9]])

        for radius in (0.0, 1.5, 3.0, 4.0):
            images = periodic_images_near_path(fractional, lattice, path, radius)
            assert images == _images_near_path_by_brute_force(fractional, lattice, path, radius)
        assert len(periodic_images_near_path(fractional, lattice, path, 4.0)) > len(fractional)

    def test_periodic_images_near_path_along_a_cell_edge_keeps_both_corner_images(self) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        lattice = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]])
        fractional = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
        path = [[0.0, 0.0, 0.0], [0.0, 0.0, 6.0]]

        images = periodic_images_near_path(fractional, lattice, path, 0.5)

        assert images == [(0, (0, 0, 0)), (0, (0, 0, 1))]

    def test_periodic_images_near_path_lists_each_position_once_when_the_radius_exceeds_the_cell(
        self,
    ) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        lattice = np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
        fractional = [[0.1, 0.2, 0.3], [0.6, 0.6, 0.6]]
        point = [[1.5, 1.5, 1.5]]

        images = periodic_images_near_path(fractional, lattice, point, 4.0)

        assert images == _images_near_path_by_brute_force(fractional, lattice, point, 4.0)
        positions = np.array(
            [(np.asarray(fractional[index]) + shift) @ lattice for index, shift in images]
        )
        separations = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
        np.fill_diagonal(separations, np.inf)
        assert separations.min() > 1e-6
        # Both atoms are kept at several images each.
        assert {index for index, _shift in images} == {0, 1}
        assert len(images) > 2 * 8

    def test_periodic_images_near_path_for_a_same_site_hop_to_the_next_cell(self) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        lattice = np.array([[3.2, 0.0, 0.0], [-1.6, 2.771281, 0.0], [0.0, 0.0, 5.0]])
        # The muon site at (0, 0, 0.5) hops to its own image one cell along a.
        fractional = [[0.5, 0.0, 0.5], [1.0 / 3.0, 2.0 / 3.0, 0.25]]
        start = np.array([0.0, 0.0, 0.5]) @ lattice
        end = np.array([1.0, 0.0, 0.5]) @ lattice

        images = periodic_images_near_path(fractional, lattice, [start, end], 1.0)

        assert (0, (0, 0, 0)) in images
        assert images == _images_near_path_by_brute_force(fractional, lattice, [start, end], 1.0)

    def test_periodic_images_near_path_without_a_path_or_with_a_negative_radius_is_empty(
        self,
    ) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        lattice = np.eye(3) * 4.0
        assert periodic_images_near_path([[0.5, 0.5, 0.5]], lattice, [], 4.0) == []
        assert periodic_images_near_path([], lattice, [[0.0, 0.0, 0.0]], 4.0) == []
        assert periodic_images_near_path([[0.5, 0.5, 0.5]], lattice, [[2.0, 2.0, 2.0]], -1.0) == []

    def test_periodic_images_near_band_keeps_an_atom_that_comes_near_in_any_frame(self) -> None:
        from mufinder.science.energy_barriers import (
            periodic_images_near_band,
            periodic_images_near_path,
        )

        lattice = np.diag([6.0, 6.0, 6.0])
        path = [[1.0, 3.0, 3.0], [5.0, 3.0, 3.0]]
        # The second atom is 2.5 Å from the path in the first frame and 1.5 Å in the last.
        frames = [
            [[0.5, 0.5, 0.5], [0.5, 0.5 + 2.5 / 6.0, 0.5]],
            [[0.5, 0.5, 0.5], [0.5, 0.5 + 1.5 / 6.0, 0.5]],
        ]

        assert periodic_images_near_path(frames[0], lattice, path, 2.0) == [(0, (0, 0, 0))]
        assert periodic_images_near_band(frames, lattice, path, 2.0) == [
            (0, (0, 0, 0)),
            (1, (0, 0, 0)),
        ]
        assert periodic_images_near_band([], lattice, path, 2.0) == []

    def test_periodic_images_near_path_refuses_a_flat_cell(self) -> None:
        from mufinder.science.energy_barriers import EnergyBarrierError, periodic_images_near_path

        flat = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [4.0, 4.0, 0.0]]
        with pytest.raises(EnergyBarrierError):
            periodic_images_near_path([[0.5, 0.5, 0.5]], flat, [[0.0, 0.0, 0.0]], 4.0)

    def test_unwrapped_frames_keeps_every_atom_on_its_side_of_the_cell_boundary(self) -> None:
        from mufinder.science.energy_barriers import unwrapped_frames

        lattice = np.diag([5.0, 5.0, 5.0])
        frames = [
            [[0.98, 0.5, 0.5], [0.5, 0.5, 0.5]],
            [[0.02, 0.5, 0.5], [0.55, 0.5, 0.5]],
            [[0.06, 0.5, 0.5], [0.95, 0.5, 0.5]],
        ]

        unwrapped = unwrapped_frames(frames, lattice)

        np.testing.assert_allclose(
            unwrapped,
            [
                [[0.98, 0.5, 0.5], [0.5, 0.5, 0.5]],
                [[1.02, 0.5, 0.5], [0.55, 0.5, 0.5]],
                [[1.06, 0.5, 0.5], [0.95, 0.5, 0.5]],
            ],
        )
        assert unwrapped_frames([], lattice) == []

    @pytest.mark.parametrize("pass_size", [1, 7, 1 << 16])
    def test_periodic_images_search_gives_one_answer_whatever_its_pass_size(
        self, monkeypatch, pass_size
    ) -> None:
        from mufinder.science.energy_barriers import (
            periodic_images_near_band,
            periodic_images_near_path,
        )

        monkeypatch.setattr(eb, "_IMAGE_SEARCH_PASS", pass_size)
        lattice = np.array([[4.0, 0.0, 0.0], [2.9, 3.1, 0.0], [1.2, -0.8, 3.6]])
        rng = np.random.default_rng(11)
        frames = [rng.uniform(-0.1, 1.1, size=(9, 3)) for _ in range(3)]
        track = np.array([[0.2, 0.1, 0.3], [2.6, 1.9, 1.4], [5.1, 2.2, 3.9]])

        expected_band = sorted(
            {
                image
                for frame in frames
                for image in _images_near_path_by_brute_force(frame, lattice, track, 3.0)
            }
        )

        assert periodic_images_near_path(frames[0], lattice, track, 3.0) == (
            _images_near_path_by_brute_force(frames[0], lattice, track, 3.0)
        )
        assert periodic_images_near_band(frames, lattice, track, 3.0) == expected_band

    def test_periodic_images_near_path_keeps_an_image_on_the_radius_after_rounding(self) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        # 0.1 × 3 Å is 0.30000000000000004 Å in floating point: on the radius, so kept.
        images = periodic_images_near_path(
            [[0.1, 0.0, 0.0]], np.diag([3.0, 3.0, 3.0]), [[0.0, 0.0, 0.0]], 0.3
        )

        assert (0, (0, 0, 0)) in images
