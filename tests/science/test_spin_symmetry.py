"""The spin policy: which operations a muon hop uses in a collinear magnet, and who asks for them."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import Structure
from mufinder.science import energy_barriers as eb
from mufinder.science.spglib_compat import spglib_cell
from mufinder.science.spin_symmetry import (
    SpinSymmetry,
    SpinSymmetryPolicy,
    spin_policy_for_charge_state,
    spin_symmetry,
)
from tests.support.structures import host_structure, relaxed_muon_supercell
from tests.support.symmetry_hosts import magnetic_cof2_host

SRC = Path(__file__).resolve().parents[2] / "src" / "mufinder"


def _cell() -> tuple:
    """Two Si in a 5 Å cube: the body-centre translation swaps them."""

    cell = spglib_cell(host_structure())
    assert cell is not None
    return cell


@pytest.mark.parametrize(
    ("spins", "charge_state", "policy", "kept", "label"),
    [
        # Equal and opposite spins: the swap reverses every spin.
        (
            [2.0, -2.0],
            POSITIVE_MUON_CHARGE_STATE,
            SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS,
            96,
            "spin-preserving and spin-reversing symmetry",
        ),
        ([2.0, -2.0], MUONIUM_CHARGE_STATE, SpinSymmetryPolicy.KEEP_SPINS, 48, None),
        # An unknown charge state is treated as a positive muon.
        ([2.0, -2.0], None, SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS, 96, None),
        # Unequal moments: the swap keeps neither pattern, so the charge state does not matter.
        (
            [2.0, -1.0],
            POSITIVE_MUON_CHARGE_STATE,
            SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS,
            48,
            None,
        ),
        (
            [2.0, -1.0],
            MUONIUM_CHARGE_STATE,
            SpinSymmetryPolicy.KEEP_SPINS,
            48,
            "spin-preserving symmetry",
        ),
        # No spins and all-zero spins: crystal symmetry, with nothing missing.
        (None, MUONIUM_CHARGE_STATE, SpinSymmetryPolicy.CRYSTAL, 96, "crystal symmetry"),
        ([0.0, 0.0], MUONIUM_CHARGE_STATE, SpinSymmetryPolicy.CRYSTAL, 96, "crystal symmetry"),
        # Spins of the wrong length cannot be used, and the label says so.
        (
            [2.0],
            MUONIUM_CHARGE_STATE,
            SpinSymmetryPolicy.CRYSTAL,
            96,
            "crystal symmetry (host spins do not match its atoms)",
        ),
    ],
)
def test_the_policy_keeps_the_operations_its_charge_state_allows(
    spins: list[float] | None,
    charge_state: str | None,
    policy: SpinSymmetryPolicy,
    kept: int,
    label: str | None,
) -> None:
    symmetry = spin_symmetry(_cell(), spins, charge_state=charge_state, symprec=1e-3)

    assert symmetry is not None
    assert symmetry.policy is policy
    assert symmetry.crystal_operation_count == 96
    assert len(symmetry.rotations) == len(symmetry.translations) == kept
    assert symmetry.lowers_crystal_symmetry is (kept < 96)
    if label is not None:
        assert symmetry.label == label


def test_charge_states_map_to_their_policies() -> None:
    assert spin_policy_for_charge_state("muonium") is SpinSymmetryPolicy.KEEP_SPINS
    assert spin_policy_for_charge_state("Muonium") is SpinSymmetryPolicy.KEEP_SPINS
    assert spin_policy_for_charge_state("positive_muon") is SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS
    assert spin_policy_for_charge_state(None) is SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS


def test_non_collinear_moments_are_no_usable_spin_data() -> None:
    host = host_structure(
        properties={
            "atomic_spins": [2.0, -2.0],
            "magnetic_structure": {
                "moments": [{"vector": [1.0, 0.0, 0.0]}, {"vector": [0.0, 1.0, 0.0]}]
            },
        }
    )
    reactant = relaxed_muon_supercell(host, (1, 1, 1), (0.25, 0.25, 0.25))

    symmetry = eb.hop_symmetry_operations(host, reactant, charge_state=MUONIUM_CHARGE_STATE)

    assert symmetry is not None
    assert symmetry.policy is SpinSymmetryPolicy.CRYSTAL
    assert not symmetry.lowers_crystal_symmetry
    assert symmetry.label == "crystal symmetry (host spins are not collinear)"


@pytest.mark.parametrize(
    ("spins", "positive", "muonium"),
    [
        # Antiferromagnet: half the supercell's operations reverse every spin.
        ((3.0, -3.0), 128, 64),
        # Unequal-moment ferrimagnet: no operation reverses every spin.
        ((3.0, -1.0), 64, 64),
        # No spins.
        (None, 128, 128),
    ],
)
def test_cof2_operations_per_charge_state(
    spins: tuple[float, float] | None, positive: int, muonium: int
) -> None:
    host = magnetic_cof2_host(spins)
    reactant = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0))

    counts = [
        len(eb.hop_symmetry_operations(host, reactant, charge_state=charge).rotations)
        for charge in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE)
    ]

    assert counts == [positive, muonium]


def _cof2_4c_hops(host: Structure, charge_state: str) -> list[eb.MuonPath]:
    reactant = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0))
    return list(
        eb.enumerate_distinct_muon_paths(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=reactant,
            max_distance_ang=3.4,
            charge_state=charge_state,
        )
    )


def test_muonium_hops_in_an_antiferromagnet_keep_the_host_spins() -> None:
    # The 1.59 Å hop along c ends beside the other Co sublattice: only an operation that
    # reverses every spin brings the relaxed 4c site there, so it is a positive muon's
    # hop but not muonium's, and every muonium hop's ends are images of the relaxed site.
    host = magnetic_cof2_host((3.0, -3.0))
    positive = _cof2_4c_hops(host, POSITIVE_MUON_CHARGE_STATE)
    muonium = _cof2_4c_hops(host, MUONIUM_CHARGE_STATE)

    assert [round(path.length_ang, 2) for path in positive] == [1.59, 3.18, 3.32, 3.32]
    assert 1.59 not in [round(path.length_ang, 2) for path in muonium]
    reactant = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0))
    reachable = eb.hop_endpoints_reachable(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=reactant,
        hops=[(path.start_fractional, path.end_fractional) for path in muonium],
        charge_state=MUONIUM_CHARGE_STATE,
    )
    assert all(start and end for start, end in reachable)
    # The positive muon's 1.59 Å hop ends at a position muonium cannot reach.
    along_c = next(path for path in positive if round(path.length_ang, 2) == 1.59)
    assert eb.hop_endpoints_reachable(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=reactant,
        hops=[(along_c.start_fractional, along_c.end_fractional)],
        charge_state=MUONIUM_CHARGE_STATE,
    ) == [(True, False)]


def test_a_stored_muonium_hop_listed_with_spin_reversal_asks_for_its_hops_again() -> None:
    # Hops listed before one policy applied gave muonium the positive muon's 1.59 Å hop,
    # whose end only a spin-reversing operation reaches; such a stored hop is kept as
    # saved, and building it says to add the hops again.
    host = magnetic_cof2_host((3.0, -3.0))
    reactant = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0))
    along_c = next(
        path
        for path in _cof2_4c_hops(host, POSITIVE_MUON_CHARGE_STATE)
        if round(path.length_ang, 2) == 1.59
    )

    with pytest.raises(eb.EnergyBarrierError, match="Add hops again"):
        eb.prepare_transition_state_structures(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=reactant,
            reactant_anchor_fractional=along_c.start_fractional,
            product_anchor_fractional=along_c.end_fractional,
            charge_state=MUONIUM_CHARGE_STATE,
        )


def test_a_ferrimagnet_gives_both_charge_states_the_same_hops() -> None:
    host = magnetic_cof2_host((3.0, -1.0))

    assert [path.length_ang for path in _cof2_4c_hops(host, POSITIVE_MUON_CHARGE_STATE)] == [
        path.length_ang for path in _cof2_4c_hops(host, MUONIUM_CHARGE_STATE)
    ]


# --- Magnetic counterparts ---------------------------------------------------------------


def _cof2_counterparts(
    spins: tuple[float, float] | None,
    charge_state: str,
    catalogue: tuple[tuple[float, float, float], ...] = (),
    repeats: tuple[int, int, int] = (2, 2, 2),
) -> tuple[eb.MagneticCounterpart, ...]:
    host = magnetic_cof2_host(spins)
    return eb.magnetic_counterparts(
        pristine_structure=host,
        site_structure=relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0)),
        catalogue_structures=[
            relaxed_muon_supercell(host, repeats, position) for position in catalogue
        ],
        charge_state=charge_state,
    )


@pytest.mark.parametrize(
    ("spins", "charge_state"),
    [
        # Muonium in the antiferromagnet: the operations that reverse every spin go.
        ((3.0, -3.0), MUONIUM_CHARGE_STATE),
        # The ferrimagnet has no spin-reversing operation, so both charge states lose them.
        ((3.0, -1.0), POSITIVE_MUON_CHARGE_STATE),
        ((3.0, -1.0), MUONIUM_CHARGE_STATE),
    ],
)
def test_a_site_has_a_magnetic_counterpart_where_the_spins_lower_the_symmetry(
    spins: tuple[float, float], charge_state: str
) -> None:
    (counterpart,) = _cof2_counterparts(spins, charge_state)

    # The 4c site beside the other Co sublattice, 1.59 Å along c.
    assert counterpart.host_position == pytest.approx((0.0, 0.5, 0.5))
    assert counterpart.position == pytest.approx((0.0, 0.25, 0.25))
    assert counterpart.distance_ang == pytest.approx(1.59, abs=0.01)
    assert not counterpart.in_catalogue
    # A catalogued site at any member of the class covers it: here (0.5, 0, 0.5) in the
    # host cell, an image of (0, 0.5, 0.5) under the spin-aware operations.
    for position in ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):
        (covered,) = _cof2_counterparts(spins, charge_state, catalogue=(position,))
        assert covered.in_catalogue
    # An image of the site itself does not, nor a site relaxed in another cell.
    (uncovered,) = _cof2_counterparts(spins, charge_state, catalogue=((0.5, 0.0, 0.0),))
    assert not uncovered.in_catalogue
    (other_cell,) = _cof2_counterparts(
        spins, charge_state, catalogue=((0.0, 0.5, 0.5),), repeats=(2, 2, 3)
    )
    assert not other_cell.in_catalogue


def test_a_catalogued_counterpart_whose_whole_cell_drifted_still_counts() -> None:
    host = magnetic_cof2_host((3.0, -3.0))
    site = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0))
    drifted = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.5))
    # Muon and host moved together by 0.3 Å along a: the same physical site.
    shift = np.array([0.3 / np.linalg.norm(drifted.lattice_vectors[0]), 0.0, 0.0])
    drifted.fractional_positions = [
        list(np.asarray(row) + shift) for row in drifted.fractional_positions
    ]

    (counterpart,) = eb.magnetic_counterparts(
        pristine_structure=host,
        site_structure=site,
        catalogue_structures=[drifted],
        charge_state=MUONIUM_CHARGE_STATE,
    )

    assert counterpart.in_catalogue


@pytest.mark.parametrize(
    ("spins", "charge_state"),
    [
        # A positive muon in the antiferromagnet keeps every crystal operation.
        ((3.0, -3.0), POSITIVE_MUON_CHARGE_STATE),
        # A ferromagnet keeps every crystal operation for both charge states.
        ((3.0, 3.0), POSITIVE_MUON_CHARGE_STATE),
        ((3.0, 3.0), MUONIUM_CHARGE_STATE),
        # No spins: crystal symmetry.
        (None, MUONIUM_CHARGE_STATE),
    ],
)
def test_no_magnetic_counterpart_when_the_spins_keep_the_crystal_symmetry(
    spins: tuple[float, float] | None, charge_state: str
) -> None:
    assert _cof2_counterparts(spins, charge_state) == ()


def test_no_magnetic_counterpart_when_the_spin_operations_are_not_a_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A chain of four atoms, 3 Å apart, and a muon between the first two.
    host = Structure(
        label="Chain",
        lattice_vectors=[[12.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"] * 4,
        fractional_positions=[[index / 4, 0.0, 0.0] for index in range(4)],
    )
    site = relaxed_muon_supercell(host, (1, 1, 1), (0.125, 0.5, 0.0))
    # Moments that match only within the spin tolerance can keep one step along the
    # chain but not two: the identity and that step split the four images in two
    # pairs, though the step takes the second image of the first pair to the next one.
    step = SpinSymmetry(
        rotations=np.array([np.eye(3), np.eye(3)]),
        translations=np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]),
        policy=SpinSymmetryPolicy.KEEP_SPINS,
        crystal_operation_count=64,
    )
    monkeypatch.setattr(eb, "_hop_symmetry", lambda *_args, **_kwargs: step)

    assert (
        eb.magnetic_counterparts(
            pristine_structure=host, site_structure=site, charge_state=MUONIUM_CHARGE_STATE
        )
        == ()
    )


def test_a_stored_end_within_tolerance_of_any_image_is_reachable() -> None:
    host = host_structure()
    # Inversion takes x = 0.00004 to -0.00004, closer than the tolerance: an end
    # within the tolerance of that image only is still an image, as NEB alignment finds.
    relaxed = relaxed_muon_supercell(host, (1, 1, 1), (0.00004, 0.5, 0.5))

    (reachable,) = eb.hop_endpoints_reachable(
        pristine_structure=host,
        reactant_structure=relaxed,
        product_structure=relaxed,
        hops=[((-0.00012, 0.5, 0.5), (0.00004, 0.5, 0.5))],
    )

    assert reachable == (True, True)


# --- One set for every consumer ---------------------------------------------------------

#: Energy Barriers modules: none of them chooses a spin filter itself.
_CONSUMER_MODULES = (
    "science/energy_barriers.py",
    "services/source_candidates.py",
    "services/energy_barrier_hops.py",
    "services/principal_zpes.py",
    "app/workflow_controllers/energy_barriers.py",
    "app/transition_state_explorer_widget.py",
)
#: The functions of ``science/energy_barriers.py`` that may detect symmetry without the
#: policy: the bare crystal operations (for a diagnostic message) and the host's Wyckoff
#: positions, which are crystallographic.
_CRYSTALLOGRAPHIC_FUNCTIONS = {"_crystal_operations", "_corridor_special_wyckoff_points"}


def _calls_by_function(tree: ast.Module, name: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                callee = node.func
                called = callee.id if isinstance(callee, ast.Name) else getattr(callee, "attr", "")
                if called == name:
                    found[function.name] = found.get(function.name, 0) + 1
    return found


def test_no_energy_barriers_module_chooses_its_own_spin_filter() -> None:
    for relative in _CONSUMER_MODULES:
        text = (SRC / relative).read_text(encoding="utf-8")
        assert "preserve_muon_spin" not in text, relative
        assert "MUONIUM_CHARGE_STATE" not in text or relative.startswith("services/"), relative

    tree = ast.parse((SRC / "science/energy_barriers.py").read_text(encoding="utf-8"))
    assert _calls_by_function(tree, "spin_symmetry") == {"_hop_symmetry": 1}
    assert set(_calls_by_function(tree, "symmetry_operations")) <= _CRYSTALLOGRAPHIC_FUNCTIONS
    # The crystal operations say why an endpoint is unreachable, and give the crystal
    # orbit that the policy's operations split into magnetic counterparts.
    assert set(_calls_by_function(tree, "_crystal_operations")) == {
        "_transform_structure_by_symmetry",
        "magnetic_counterparts",
    }


def _cof2_endpoints() -> tuple[Structure, Structure, Structure, eb.MuonPath]:
    host = magnetic_cof2_host((3.0, -3.0))
    reactant = relaxed_muon_supercell(host, (2, 2, 2), (0.0, 0.5, 0.0))
    path = _cof2_4c_hops(host, MUONIUM_CHARGE_STATE)[0]
    return host, reactant, reactant, path


def test_every_consumer_asks_the_policy_for_the_charge_state_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, reactant, product, path = _cof2_endpoints()
    asked: list[str | None] = []
    real = eb.spin_symmetry

    def spy(*args, charge_state, **kwargs):
        asked.append(charge_state)
        return real(*args, charge_state=charge_state, **kwargs)

    monkeypatch.setattr(eb, "spin_symmetry", spy)
    endpoints = {
        "pristine_structure": host,
        "reactant_structure": reactant,
        "product_structure": product,
        "charge_state": MUONIUM_CHARGE_STATE,
    }
    hop = (path.start_fractional, path.end_fractional)
    lattice = np.asarray(reactant.lattice_vectors, dtype=float)
    consumers = {
        "enumerate_distinct_muon_paths": lambda: eb.enumerate_distinct_muon_paths(
            max_distance_ang=3.4, **endpoints
        ),
        "equivalent_path_indexes": lambda: eb.equivalent_path_indexes(
            paths=[path], hops=[hop], **endpoints
        ),
        "hop_endpoints_reachable": lambda: eb.hop_endpoints_reachable(hops=[hop], **endpoints),
        "prepare_transition_state_structures": lambda: eb.prepare_transition_state_structures(
            reactant_anchor_fractional=path.start_fractional,
            product_anchor_fractional=path.end_fractional,
            **endpoints,
        ),
        "discover_transition_state_candidates": lambda: eb.discover_transition_state_candidates(
            start_fractional=path.start_fractional,
            end_fractional=path.end_fractional,
            **endpoints,
        ),
        "nearest_symmetry_image": lambda: eb.nearest_symmetry_image(
            host,
            reactant,
            (0.1, 0.2, 0.3),
            (0.3, 0.2, 0.1),
            charge_state=MUONIUM_CHARGE_STATE,
        ),
        "site_image_rotation": lambda: eb.site_image_rotation(
            pristine_structure=host,
            site_structure=reactant,
            image_cartesian=tuple(np.asarray(path.start_fractional) @ lattice),
            charge_state=MUONIUM_CHARGE_STATE,
        ),
        "hop_symmetry_operations": lambda: eb.hop_symmetry_operations(
            host, reactant, charge_state=MUONIUM_CHARGE_STATE
        ),
    }
    for name, consume in consumers.items():
        asked.clear()
        consume()
        assert asked, name
        assert set(asked) == {MUONIUM_CHARGE_STATE}, name


def test_discovery_and_enumeration_use_the_same_operations() -> None:
    host, reactant, product, path = _cof2_endpoints()

    discovery = eb.discover_transition_state_candidates(
        pristine_structure=host,
        reactant_structure=reactant,
        product_structure=product,
        start_fractional=path.start_fractional,
        end_fractional=path.end_fractional,
        charge_state=MUONIUM_CHARGE_STATE,
    )

    assert discovery.symmetry_label == "spin-preserving symmetry"
    assert discovery.candidates
