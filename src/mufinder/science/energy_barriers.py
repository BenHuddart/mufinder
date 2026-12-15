"""Symmetry-guided helpers for Energy Barriers workflows."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import combinations
import logging
import math
from typing import Literal, Sequence

from ase import Atoms
from ase.build import make_supercell
from ase.constraints import FixAtoms
from ase.mep import NEB, idpp_interpolate
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.spatial import Delaunay, cKDTree

from mufinder.castep_io.ts_parser import TransitionStateImage
from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.magnetic_properties import (
    MISMATCHED_SPIN_DATA,
    NON_COLLINEAR_SPIN_DATA,
    collinear_spins_from_structure,
    has_nonzero_spins,
    unusable_spin_data,
    propagation_vector_from_structure,
)
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.ase_bridge import is_muon_label, structure_to_ase_atoms
from mufinder.science.lattice import (
    cartesian_to_fractional,
    fractional_to_cartesian,
    lattice_matrix,
    lattice_plane_heights,
    nearest_image_delta,
    nearest_image_delta_matrix,
    nearest_image_deltas,
    nearest_image_distance,
    nearest_image_distance_matrix,
    nearest_image_within,
    shortest_translation_length,
    wrap_fractional,
)
from mufinder.science.lattice import wrap_fractional_array as _wrap_unit
from mufinder.science.muon_distortion import rigid_host_drift_median_supercell_fractional
from mufinder.science.site_symmetry import (
    Exclusion,
    SiteJudgement,
    SiteVerdict,
    judge_site,
    site_pair_action,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    SymmetryOperations,
    spglib_cell,
    symmetry_operations,
    symmetry_orbit,
)
from mufinder.science.spin_symmetry import (
    MISMATCHED_SPINS,
    NON_COLLINEAR_SPINS,
    SPIN_MATCH_RELATIVE_TOLERANCE,
    SpinSymmetry,
    SpinSymmetryPolicy,
    spin_policy_for_charge_state,
    spin_symmetry,
)
from mufinder.science.supercell import build_supercell_structure
from mufinder.science.supercell_matching import detect_supercell_matrix_from_lattices
from mufinder.science.uep import UepField, plane_basis_from_normal
from mufinder.science.wyckoff_analysis import (
    SymmetryLocus,
    project_to_symmetry_locus,
    wyckoff_label_for_position,
)


_LOGGER = logging.getLogger(__name__)


# Number of images used for the internal IDPP interpolation. Odd so there is an exact
# central image at reaction coordinate 0.5 -- the only image CASTEP consumes (it places the
# intermediate at the climbing image and re-interpolates each half-band linearly).
_IDPP_BAND_IMAGES = 7
# Accept the IDPP intermediate unless it reduces the muon's clearance from neighbouring atoms
# by more than this margin (Angstrom) versus the plain linear midpoint -- a cheap safety net
# against a misbehaving optimiser, while still using IDPP for ties and improvements.
_IDPP_CLEARANCE_MARGIN_ANG = 1e-3
# ``Atoms.info`` key for the pristine supercell's collinear spins; present only when the
# host has them, for :func:`_hop_symmetry`.
_PATH_SYMMETRY_SPINS = "mufinder_path_symmetry_spins"
#: Why the host's spins cannot be used, when it has spins that cannot.
_PATH_SYMMETRY_UNUSABLE_SPINS = "mufinder_path_symmetry_unusable_spins"
# Images of one band share a cell, which the `.ts` file repeats digit for digit.
_BAND_CELL_TOLERANCE_ANG = 1e-6
# Candidate atom images a periodic-image search tests in one pass (about 6 MB of work arrays).
_IMAGE_SEARCH_PASS = 1 << 16
# How far past the radius an atom image still counts as within it, for rounding.
_IMAGE_DISTANCE_TOLERANCE_ANG = 1e-9
#: How far, in Å, a muon may sit from the image of a site calculation's muon that
#: :func:`site_image_rotation` matches it to. It admits a calculation run on a slightly
#: different relaxation of the site (0.03 Å for the GdRu2Si2 phonons of site 2) and is
#: far below the distance between two muon sites.
SITE_IMAGE_MATCH_TOLERANCE_ANG = 0.1
#: What :func:`site_image_rotation` raises when no image of the muon is at the position.
SITE_IMAGE_MISMATCH_MESSAGE = (
    "The site's muon is not symmetry-equivalent to the muon of its phonon calculation."
)


class EnergyBarrierError(ValueError):
    """Raised when an Energy Barriers input cannot be prepared."""


# A hop direction's components, as a fraction of the largest, count as zero or as a
# simple ratio within this tolerance, up to this integer index.
_DIRECTION_TOLERANCE = 0.02
_DIRECTION_MAX_INDEX = 6


@dataclass(frozen=True, slots=True)
class MuonPath:
    """One symmetry-distinct muon path between two relaxed structures."""

    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    length_ang: float


@dataclass(frozen=True, slots=True)
class MagneticCounterpart:
    """Positions a muon site reaches only by a crystal operation the hop symmetry excludes.

    In a collinear magnet the hop operations (:func:`hop_symmetry_operations`) can be
    fewer than the crystal's. The crystal orbit of a relaxed site then splits into
    classes, one per orbit of the hop operations: the site's own class, and its
    magnetic counterparts. A counterpart is crystallographically the same site but
    magnetically different, so it is not a copy of the relaxed site and a hop to it
    needs a muon relaxed there.
    """

    #: The member of the class nearest the site, as wrapped fractional coordinates of
    #: the site's cell.
    position: tuple[float, float, float]
    #: ``position`` as wrapped fractional coordinates of the host cell.
    host_position: tuple[float, float, float]
    #: Distance, in Å, from the site to ``position`` (minimum image).
    distance_ang: float
    #: Whether a catalogued site lies within ``SITE_IMAGE_MATCH_TOLERANCE_ANG`` of a
    #: member of the class.
    in_catalogue: bool


@dataclass(frozen=True, slots=True)
class CatalogueMatch:
    """A catalogued muon site within the match tolerance of a transition-state candidate.

    The site's muon, or an image of it under the hop operations, lies within
    :data:`SITE_IMAGE_MATCH_TOLERANCE_ANG` (minimum image) of the candidate. A match
    records only that: it says nothing about the energy at the candidate or about a
    route between the hop's sites.
    """

    #: The catalogued site's key, as the caller gave it.
    key: str
    #: Distance in Å from the candidate to the nearest matching image (minimum image).
    distance_ang: float
    #: Whether only a symmetry image other than the site's own position matches.
    symmetry_copy: bool


@dataclass(frozen=True, slots=True)
class PreparedTransitionState:
    """Reactant/product structures aligned to one selected transition path."""

    reactant: Structure
    product: Structure


#: The candidate generators, in the order that names a merged candidate's ``source``:
#: the symmetry-element search first, then the geometric seeds.
CANDIDATE_METHODS = (
    "symmetry_locus",
    "wyckoff",
    "voronoi_aperture",
    "idpp_midpoint",
    "catalogue_site",
)
#: Generators whose candidates with no verified hop operation are geometric extras.
GEOMETRIC_EXTRA_METHODS = frozenset({"wyckoff", "voronoi_aperture"})
#: Candidates closer than this to a host atom rank last, with those on an atom. It sits
#: below typical muon–anion bond lengths of about 1.0 Å, so a candidate bonded to an
#: anion is not demoted. It ranks only: no candidate is removed, and generation,
#: positions and saved records do not depend on it.
TS_CANDIDATE_CLEARANCE_FLOOR_ANG = 0.8


#: The verdicts in search order; the chooser ranks clear candidates by it.
_VERDICT_RANK = {
    SiteVerdict.ZERO_FORCE_AT_MIDPOINT: 0,
    SiteVerdict.EXCHANGE_AXIS: 1,
    SiteVerdict.EXCHANGE_PLANE: 2,
    SiteVerdict.LINE_THROUGH_BOTH_SITES: 3,
    SiteVerdict.PLANE_THROUGH_BOTH_SITES: 4,
    SiteVerdict.GEOMETRIC_SEED: 5,
    SiteVerdict.SYMMETRY_UNDETERMINED: 6,
    SiteVerdict.NOT_A_DIRECT_SADDLE: 7,
}


class HopSymmetry(StrEnum):
    """What the site symmetry of a hop's sampled positions found, for the line above them.

    ``CONSTRAINED``: at least one sampled position is judged an exchange point or a
    point on a line or plane through both sites (:data:`CONSTRAINING_VERDICTS`).
    ``IDENTITY_ONLY``: every sampled position's site symmetry is verified to be the
    identity alone. ``UNDETERMINED``: the host's symmetry could not be detected.
    ``MIXED``: anything else, which has no line.
    """

    CONSTRAINED = "constrained"
    IDENTITY_ONLY = "identity_only"
    UNDETERMINED = "undetermined"
    MIXED = "mixed"


#: How close (Å) a candidate must be to an endpoint muon to coincide with it. Fixed, so a
#: host-clearance setting never changes a verdict.
ENDPOINT_COINCIDENCE_TOLERANCE_ANG = 0.05

#: Verdicts that make the force along the straight hop zero by symmetry.
ZERO_ALONG_HOP_VERDICTS = frozenset(
    {SiteVerdict.ZERO_FORCE_AT_MIDPOINT, SiteVerdict.EXCHANGE_AXIS, SiteVerdict.EXCHANGE_PLANE}
)
#: Verdicts that put both sites on the candidate's line or plane.
THROUGH_BOTH_VERDICTS = frozenset(
    {SiteVerdict.LINE_THROUGH_BOTH_SITES, SiteVerdict.PLANE_THROUGH_BOTH_SITES}
)
#: Verdicts that constrain the hop: a ``CONSTRAINED`` hop has a row with one of them.
CONSTRAINING_VERDICTS = ZERO_ALONG_HOP_VERDICTS | THROUGH_BOTH_VERDICTS


@dataclass(frozen=True, slots=True)
class HopOperation:
    """One path-symmetry operation lifted onto a hop's unwrapped endpoints.

    In supercell fractional coordinates the lifted map is
    ``x -> rotation @ x + translation - lattice_shift``. With
    ``exchanges_endpoints`` it sends the unwrapped start to the unwrapped end and
    the end to the start; otherwise it fixes both. It is tested on the pristine
    host's operations (with its collinear spins) and the endpoints' muon positions.
    """

    rotation: tuple[tuple[float, float, float], ...]
    translation: tuple[float, float, float]
    lattice_shift: tuple[int, int, int]
    exchanges_endpoints: bool

    def image(self, fractional: Sequence[float] | np.ndarray) -> np.ndarray:
        """The lifted image of an unwrapped fractional position, with no wrapping."""

        point = np.asarray(fractional, dtype=float).reshape(3)
        return (
            np.asarray(self.rotation, dtype=float) @ point
            + np.asarray(self.translation, dtype=float)
            - np.asarray(self.lattice_shift, dtype=float)
        )


@dataclass(frozen=True, slots=True)
class TransitionStateCandidate:
    """One ranked candidate transition state along a muon hop."""

    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    fractional_position: tuple[float, float, float]
    unwrapped_fractional_position: tuple[float, float, float]
    cartesian_position_ang: tuple[float, float, float]
    locus: SymmetryLocus
    locus_dimension: int
    symmetry_constraint_count: int
    stabilizer_order: int
    exchanges_endpoints: bool
    wyckoff_label: str
    site_symmetry_symbol: str | None
    clearance_ang: float
    path_length_ang: float
    reaction_coordinate: float
    lateral_offset_ang: float
    source: str
    uep_potential_ev: float | None = None
    #: Every generator that produced this position, in :data:`CANDIDATE_METHODS` order;
    #: ``source`` is the first of them.
    generating_methods: tuple[str, ...] = ()
    #: The non-identity lifted hop operations that fix the unwrapped position and
    #: swap the endpoints; ``exchanges_endpoints`` is whether there is one.
    exchange_operations: tuple[HopOperation, ...] = ()
    #: The non-identity lifted hop operations that fix the unwrapped position and both
    #: endpoints, so the position lies on a line or plane through both endpoints.
    endpoint_fixing_operations: tuple[HopOperation, ...] = ()
    #: Distance in Å from the unwrapped position to the finite unwrapped hop segment.
    hop_distance_ang: float | None = None
    #: Whether the IDPP seed fell back to the linear midpoint (``idpp_midpoint`` only).
    idpp_linear_fallback: bool = False
    #: What the site symmetry at this position says about the hop; ``None`` until judged.
    site: SiteJudgement | None = None
    #: Judges any other position of the same hop, for a candidate the user moves.
    site_judge: CandidateSiteJudge | None = field(default=None, compare=False, repr=False)
    #: The position is within :data:`ENDPOINT_COINCIDENCE_TOLERANCE_ANG` of an endpoint,
    #: measured whether or not its symmetry is known.
    coincides_with_endpoint: bool = False
    #: The catalogued sites at this position (:func:`catalogue_site_matches`), nearest
    #: first; empty until the caller matches the catalogue.
    catalogue_matches: tuple[CatalogueMatch, ...] = ()

    @property
    def below_clearance_floor(self) -> bool:
        """Closer than :data:`TS_CANDIDATE_CLEARANCE_FLOOR_ANG` to a host atom: ranked last."""

        return self.clearance_ang < TS_CANDIDATE_CLEARANCE_FLOOR_ANG

    @property
    def verdict(self) -> SiteVerdict:
        """The site-symmetry verdict on this position; undetermined until judged."""

        return self.site.verdict if self.site is not None else SiteVerdict.SYMMETRY_UNDETERMINED

    @property
    def on_endpoint(self) -> bool:
        """The position coincides with one of the hop's endpoints."""

        return self.coincides_with_endpoint or (
            self.site is not None
            and self.site.exclusion in (Exclusion.ON_INITIAL_SITE, Exclusion.ON_FINAL_SITE)
        )

    @property
    def is_geometric_extra(self) -> bool:
        """A Voronoi or Wyckoff seed with no site-symmetry constraint: a ``Details`` row.

        A catalogue match keeps the seed in the main list.
        """

        methods = set(self.generating_methods or (self.source,))
        return (
            self.verdict in (SiteVerdict.GEOMETRIC_SEED, SiteVerdict.SYMMETRY_UNDETERMINED)
            and methods <= GEOMETRIC_EXTRA_METHODS
            and not self.catalogue_matches
        )


@dataclass(frozen=True, slots=True)
class TransitionStateDiscovery:
    """A hop's transition-state candidates and what its symmetry search found."""

    candidates: tuple[TransitionStateCandidate, ...]
    hop_symmetry: HopSymmetry
    #: How many non-identity lifted operations fix or exchange the hop's endpoints.
    hop_operation_count: int = 0
    #: Which operations the search used (:attr:`SpinSymmetry.label`); empty when the
    #: host's symmetry could not be detected.
    symmetry_label: str = ""
    #: The operations the search used, in the endpoints' cell, for
    #: :func:`catalogue_site_matches`; ``None`` when the host's symmetry could not be
    #: detected.
    operations: SymmetryOperations | None = field(default=None, compare=False, repr=False)
    #: What :func:`catalogue_site_candidates` needs to add candidates to this hop
    #: without searching again; ``None`` when the host's symmetry could not be detected.
    builder: _HopCandidateBuilder | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class LocusEvaluation:
    """Host clearance and optional UEP/path metrics at one point on a symmetry locus."""

    coordinates_ang: tuple[float, ...]
    fractional_position: tuple[float, float, float]
    unwrapped_fractional_position: tuple[float, float, float]
    cartesian_position_ang: tuple[float, float, float]
    clearance_ang: float
    uep_potential_ev: float | None = None
    path_length_ang: float | None = None
    reaction_coordinate: float | None = None
    lateral_offset_ang: float | None = None


@dataclass(frozen=True, slots=True)
class HopProfile:
    """Scalar profile sampled along a muon hop pathway."""

    reaction_coordinates: tuple[float, ...]
    distances_ang: tuple[float, ...]
    fractional_positions: tuple[tuple[float, float, float], ...]
    cartesian_positions_ang: tuple[tuple[float, float, float], ...]
    values: tuple[float, ...]
    unit: str


@dataclass(frozen=True, slots=True)
class NebFarmDistribution:
    """How CASTEP spreads a NEB band's images over task farms.

    ``images`` is ``TSSEARCH_MAX_PATH_POINTS`` -- the intermediate images only.
    CASTEP's first sweep also computes the two endpoints, so it distributes
    ``images + 2``; every later sweep distributes ``images``. Wall-clock per
    sweep tracks the *busiest* farm, hence ``efficiency`` below.
    """

    images: int
    farms: int
    #: Images per farm on the first sweep (endpoints included).
    first_sweep_counts: tuple[int, ...]
    #: Images per farm on every subsequent sweep -- the steady-state cost.
    steady_counts: tuple[int, ...]
    #: Steady-state parallel efficiency, ``images / (farms * max(steady_counts))``.
    #: 1.0 when every farm carries the same load.
    efficiency: float
    #: Farms with no steady-state work at all (``farms > images``).
    idle_farms: int


def neb_farm_image_counts(total_images: int, farms: int) -> tuple[int, ...]:
    """Return the per-farm image counts for a CASTEP NEB sweep.

    CASTEP gives each farm a contiguous block of images, and the first
    ``total_images % farms`` farms each take one extra image.
    """

    total = max(0, int(total_images))
    count = max(1, int(farms))
    quotient, remainder = divmod(total, count)
    return tuple(quotient + 1 if index < remainder else quotient for index in range(count))


def neb_farm_distribution(*, images: int, farms: int) -> NebFarmDistribution:
    """Describe the image-to-farm split for a NEB band.

    Used both for the configuration hint shown to the user and for
    submission-time validation, so the arithmetic lives in exactly one place.
    """

    image_count = max(0, int(images))
    farm_count = max(1, int(farms))
    steady = neb_farm_image_counts(image_count, farm_count)
    busiest = max(steady) if steady else 0
    efficiency = (image_count / (farm_count * busiest)) if busiest else 0.0
    return NebFarmDistribution(
        images=image_count,
        farms=farm_count,
        first_sweep_counts=neb_farm_image_counts(image_count + 2, farm_count),
        steady_counts=steady,
        efficiency=efficiency,
        idle_farms=sum(1 for count in steady if count == 0),
    )


def hop_symmetry_operations(
    pristine_structure: Structure,
    target_cell_structure: Structure,
    *,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tolerate_strain: bool = True,
) -> SpinSymmetry | None:
    """Return the operations hops in ``target_cell_structure``'s cell use, and their policy.

    The host is expanded, with its collinear spins and propagation vector, to the
    supercell of ``target_cell_structure`` (small strain is tolerated unless
    ``tolerate_strain`` is false, the rule hop enumeration applies), and
    :func:`mufinder.science.spin_symmetry.spin_symmetry` chooses the operations for a
    muon in ``charge_state``. Every Energy Barriers calculation that relates muon
    positions by symmetry uses this set. Returns ``None`` when the host symmetry
    cannot be detected.
    """

    pristine_supercell = (
        _pristine_supercell_for_target(pristine_structure, target_cell_structure)
        if tolerate_strain
        else _pristine_supercell(
            pristine_structure, _structure_to_atoms(target_cell_structure, require_muon=False)
        )
    )
    return _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)


def enumerate_distinct_muon_paths(
    *,
    pristine_structure: Structure,
    reactant_structure: Structure,
    product_structure: Structure,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    max_distance_ang: float | None = None,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> tuple[MuonPath, ...]:
    """Return symmetry-distinct ordered paths from reactant to product muon sites.

    Each candidate hop is a (start, end) pair of positions from the start and
    end orbits. Two hops are equivalent when one symmetry operation maps the
    start onto the other start and the end onto the other end; when both
    endpoints lie on one orbit, a hop and its reverse are also equivalent. One
    member of each class is returned: the first in order of length, then start,
    then end, each rounded so float round-off cannot choose another member. The
    operations are those of :func:`hop_symmetry_operations` for a muon in
    ``charge_state``.

    Each relaxed muon is taken with its cell's rigid host drift removed
    (:func:`cell_host_drift`), the orbits are the pristine host's, and the returned
    positions are in the reactant cell's frame: the pristine positions moved by the
    reactant's drift. The hops, their lengths and their order do not depend on the
    drift.
    """

    reactant = _structure_to_atoms(reactant_structure, require_muon=True)
    product = _structure_to_atoms(product_structure, require_muon=True)

    _validate_transition_state_cells(reactant, product)
    pristine_supercell = _pristine_supercell(pristine_structure, reactant)

    reactant_drift = cell_host_drift(pristine_structure, reactant_structure)
    reactant_muon = _wrap_unit(_single_muon_position(reactant) - reactant_drift)
    product_muon = _drift_corrected_muon(pristine_structure, product_structure, product)

    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    if symmetry is None:
        raise EnergyBarrierError("Could not determine host symmetry for path enumeration.")
    operations = symmetry.operations

    start_positions = _symmetry_equivalent_muon_positions(operations, reactant_muon, tol=tol)
    end_positions = _symmetry_equivalent_muon_positions(operations, product_muon, tol=tol)

    if max_distance_ang is None:
        max_distance_ang = _default_max_distance(
            pristine_supercell,
            reactant_muon,
            product_muon,
            start_positions,
            end_positions,
        )

    if not start_positions or not end_positions:
        return ()

    start_array = np.asarray(start_positions, dtype=float)
    end_array = np.asarray(end_positions, dtype=float)
    cell_array = np.asarray(reactant.cell.array, dtype=float)
    deltas = nearest_image_delta_matrix(start_array, end_array, cell_array)
    lengths = np.linalg.norm(deltas @ cell_array, axis=2)
    # A hop at exactly the cutoff stays in however the cells drifted (round-off).
    mask = (lengths > tol) & (lengths <= float(max_distance_ang) + _CUTOFF_ROUNDOFF_ANG)
    start_indexes, end_indexes = np.nonzero(mask)
    if start_indexes.size == 0:
        return ()

    start_keys = [_order_key(position) for position in start_array]
    end_keys = [_order_key(position) for position in end_array]
    ordered_indexes = np.asarray(
        sorted(
            range(len(start_indexes)),
            key=lambda pair: (
                round(float(lengths[start_indexes[pair], end_indexes[pair]]), 6),
                start_keys[start_indexes[pair]],
                end_keys[end_indexes[pair]],
            ),
        ),
        dtype=int,
    )
    pair_starts = start_indexes[ordered_indexes]
    pair_ends = end_indexes[ordered_indexes]
    classes = _pair_orbit_classes(
        pair_starts,
        pair_ends,
        start_array=start_array,
        end_array=end_array,
        operations=operations,
        tol=tol,
    )

    unique: dict[int, tuple[tuple[object, ...], MuonPath]] = {}
    for pair, root in enumerate(classes):
        if root in unique:
            continue
        start_index = int(pair_starts[pair])
        end_index = int(pair_ends[pair])
        length = float(lengths[start_index, end_index])
        unique[root] = (
            (round(length, 6), end_keys[end_index], start_keys[start_index]),
            MuonPath(
                start_fractional=_wrap_fractional_clean(start_array[start_index] + reactant_drift),
                end_fractional=_wrap_fractional_clean(end_array[end_index] + reactant_drift),
                length_ang=length,
            ),
        )

    return tuple(path for _key, path in sorted(unique.values(), key=lambda item: item[0]))


def equivalent_path_indexes(
    *,
    pristine_structure: Structure,
    reactant_structure: Structure,
    product_structure: Structure,
    paths: Sequence[MuonPath],
    hops: Sequence[tuple[Sequence[float], Sequence[float]]],
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> list[int | None]:
    """Return, for each stored hop, the index in ``paths`` of the path it is equivalent to.

    ``paths`` are :func:`enumerate_distinct_muon_paths` results for the same
    endpoints and charge state, and each hop is a (start, end) pair of supercell
    fractional positions, as a generated path stores them. A hop matches a path when
    one operation of :func:`hop_symmetry_operations` maps its start onto the path's start and
    its end onto the path's end (or, when both endpoints are one site, onto the end
    and start), and the two hops have the same nearest-image length. ``None`` marks
    a hop that matches no path. Hops and paths are in the reactant cell's frame, as
    :func:`enumerate_distinct_muon_paths` gives them; each is compared with the
    reactant's rigid host drift removed.
    """

    reactant = _structure_to_atoms(reactant_structure, require_muon=True)
    product = _structure_to_atoms(product_structure, require_muon=True)
    _validate_transition_state_cells(reactant, product)
    pristine_supercell = _pristine_supercell(pristine_structure, reactant)
    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    if symmetry is None or not paths:
        return [None] * len(hops)
    operations = symmetry.operations
    rotations, translations = (np.asarray(array, dtype=float) for array in operations)
    cell = reactant.cell.array
    reactant_drift = cell_host_drift(pristine_structure, reactant_structure)
    same_site = _orbits_coincide(
        np.asarray(
            _symmetry_equivalent_muon_positions(
                operations,
                _drift_corrected_muon(pristine_structure, reactant_structure, reactant),
                tol=tol,
            ),
            dtype=float,
        ),
        np.asarray(
            _symmetry_equivalent_muon_positions(
                operations,
                _drift_corrected_muon(pristine_structure, product_structure, product),
                tol=tol,
            ),
            dtype=float,
        ),
        tol=tol,
    )
    path_starts = (
        np.asarray([path.start_fractional for path in paths], dtype=float) - reactant_drift
    )
    path_ends = np.asarray([path.end_fractional for path in paths], dtype=float) - reactant_drift
    path_lengths = np.asarray([path.length_ang for path in paths], dtype=float)

    def lands_on(images: np.ndarray, targets: np.ndarray) -> np.ndarray:
        offsets = images[:, None, :] - targets[None, :, :]
        return np.all(np.abs(offsets - np.rint(offsets)) <= tol, axis=-1)

    matches: list[int | None] = []
    for start, end in hops:
        start_array = np.asarray(start, dtype=float).reshape(3) - reactant_drift
        end_array = np.asarray(end, dtype=float).reshape(3) - reactant_drift
        length = float(
            np.linalg.norm(
                nearest_image_delta_matrix([start_array], [end_array], cell)[0, 0] @ cell
            )
        )
        image_starts = rotations @ start_array + translations
        image_ends = rotations @ end_array + translations
        found = lands_on(image_starts, path_starts) & lands_on(image_ends, path_ends)
        if same_site:
            found |= lands_on(image_ends, path_starts) & lands_on(image_starts, path_ends)
        candidates = np.flatnonzero(
            found.any(axis=0) & (np.abs(path_lengths - length) <= max(tol, 1e-6 * length))
        )
        matches.append(int(candidates[0]) if candidates.size else None)
    return matches


def hop_endpoints_reachable(
    *,
    pristine_structure: Structure,
    reactant_structure: Structure,
    product_structure: Structure,
    hops: Sequence[tuple[Sequence[float], Sequence[float]]],
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> list[tuple[bool, bool]]:
    """Return, for each stored hop, whether its start and its end are images of the relaxed sites.

    A hop's start is reachable when an operation of :func:`hop_symmetry_operations` maps the
    reactant's muon onto it, within ``tol`` in each fractional coordinate as NEB
    endpoint alignment compares, and its end likewise from the product's muon. A hop
    with an unreachable endpoint needs that image relaxed separately. With no
    detectable symmetry, only the relaxed positions themselves are reachable. The
    hops are in the reactant cell's frame; each muon is taken with its own cell's
    rigid host drift removed, and the hops with the reactant's.
    """

    reactant = _structure_to_atoms(reactant_structure, require_muon=True)
    product = _structure_to_atoms(product_structure, require_muon=True)
    _validate_transition_state_cells(reactant, product)
    pristine_supercell = _pristine_supercell(pristine_structure, reactant)
    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    operations = (
        symmetry.operations
        if symmetry is not None
        else (np.eye(3).reshape(1, 3, 3), np.zeros((1, 3), dtype=float))
    )
    rotations, translations = (np.asarray(array, dtype=float) for array in operations)
    # Every operation's image, none merged, and the tolerance inclusive: the test NEB
    # endpoint alignment (:func:`_operation_onto`) makes.
    lookups = tuple(
        _PeriodicLookup(
            rotations @ _drift_corrected_muon(pristine_structure, structure, atoms) + translations,
            tol=float(np.nextafter(tol, np.inf)),
            per_coordinate=True,
        )
        for structure, atoms in ((reactant_structure, reactant), (product_structure, product))
    )
    reactant_drift = cell_host_drift(pristine_structure, reactant_structure)
    reachable: list[tuple[bool, bool]] = []
    for start, end in hops:
        found = (
            int(
                lookup.indexes((np.asarray(position, dtype=float) - reactant_drift).reshape(1, 3))[
                    0
                ]
            )
            >= 0
            for lookup, position in zip(lookups, (start, end), strict=True)
        )
        reachable.append((next(found), next(found)))
    return reachable


#: Whole-cell steps tried round each copy's start, so a copy whose start lies on a
#: cell face is kept where its end lies in the cell too.
_NEIGHBOUR_CELL_STEPS = np.asarray(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float
)


def hop_symmetry_copies(
    *,
    pristine_structure: Structure,
    frame_structure: Structure,
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """Return the symmetry copies of the directed hop ``start → end`` that lie in the cell.

    ``start_fractional`` and ``end_fractional`` are the hop's ends in
    ``frame_structure``'s fractional coordinates, the end unwrapped from the start.
    Each operation of :func:`hop_symmetry_operations` for ``charge_state`` maps the
    start and the end, in order, onto a copy; the operations act with
    ``frame_structure``'s rigid host drift taken out (:func:`cell_host_drift`), so
    the copies are in its frame. A copy is kept at each whole-cell translation that
    puts both its ends in the closed cell, within ``tol`` in each fractional
    coordinate. Copies within ``tol`` of one another are one, and the hop itself
    and its whole-cell translations are left out; a reversed hop is a copy only
    when an operation maps the hop onto it. Ordered by start, then end. Empty when
    the host symmetry cannot be detected.
    """

    symmetry = hop_symmetry_operations(
        pristine_structure,
        frame_structure,
        charge_state=charge_state,
        symprec=symprec,
        tolerate_strain=False,
    )
    if symmetry is None:
        return ()
    rotations, translations = _operations_in_frame(
        symmetry.operations, cell_host_drift(pristine_structure, frame_structure)
    )
    start = np.asarray(start_fractional, dtype=float).reshape(3)
    end = np.asarray(end_fractional, dtype=float).reshape(3)
    image_starts = rotations @ start + translations
    image_ends = rotations @ end + translations
    shifts = -np.floor(image_starts)[:, None, :] + _NEIGHBOUR_CELL_STEPS[None, :, :]
    starts = (image_starts[:, None, :] + shifts).reshape(-1, 3)
    ends = (image_ends[:, None, :] + shifts).reshape(-1, 3)
    inside = np.all((starts >= -tol) & (starts <= 1.0 + tol), axis=1) & np.all(
        (ends >= -tol) & (ends <= 1.0 + tol), axis=1
    )
    starts, ends = starts[inside], ends[inside]
    cells = np.rint(starts - start)
    itself = np.all(np.abs(starts - cells - start) <= tol, axis=1) & np.all(
        np.abs(ends - cells - end) <= tol, axis=1
    )
    copies = np.concatenate([starts, ends], axis=1)[~itself]
    duplicate = np.zeros(len(copies), dtype=bool)
    if len(copies) > 1:
        for first, second in cKDTree(copies).query_pairs(float(tol), p=np.inf):
            duplicate[max(first, second)] = True
    kept = sorted(
        (tuple(float(value) + 0.0 for value in row) for row in copies[~duplicate]),
        key=lambda row: tuple(round(value, 6) for value in row),
    )
    return tuple((row[:3], row[3:]) for row in kept)


def magnetic_counterparts(
    *,
    pristine_structure: Structure,
    site_structure: Structure,
    catalogue_structures: Sequence[Structure] = (),
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    match_tolerance_ang: float = SITE_IMAGE_MATCH_TOLERANCE_ANG,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> tuple[MagneticCounterpart, ...]:
    """Return the magnetic counterparts of ``site_structure``'s muon, nearest first.

    The crystal orbit of the muon in its cell (orbit members closer than ``tol`` in
    fractional coordinates are one) is split into orbits of
    :func:`hop_symmetry_operations` for ``charge_state``; members closer than
    ``match_tolerance_ang`` are one position. Every class other than the site's own
    is a :class:`MagneticCounterpart`. It is in the catalogue when the muon of one of
    ``catalogue_structures`` lies within ``match_tolerance_ang`` (minimum image) of a
    member; a structure in another cell is not compared. Each muon is taken with its
    cell's rigid host drift removed. Empty when the hop
    operations are the crystal's, a symmetry cannot be detected, or the hop
    operations, kept within the spin tolerance, are not a group and so leave the
    classes ambiguous.
    """

    site = _structure_to_atoms(site_structure, require_muon=True)
    pristine_supercell = _pristine_supercell(pristine_structure, site)
    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    crystal = _crystal_operations(pristine_supercell, symprec=symprec)
    if symmetry is None or crystal is None or not symmetry.lowers_crystal_symmetry:
        return ()
    cell = site.cell.array
    muon = _drift_corrected_muon(pristine_structure, site_structure, site)
    orbit = _distinct_images(crystal, muon, tol=tol)
    lookup = _PeriodicLookup(orbit, tol=tol)
    parent = list(range(len(orbit)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(first: int, second: int) -> None:
        parent[root(first)] = root(second)

    # Members within the match tolerance are one position: a fractional radius that
    # bounds the Cartesian one finds the candidates, and their minimum-image
    # distance decides.
    radius = float(match_tolerance_ang) * float(np.linalg.norm(np.linalg.inv(cell), ord=2))
    wrapped_orbit = _wrap_unit(orbit)
    near = cKDTree(wrapped_orbit, boxsize=1.0).query_pairs(
        min(radius, 0.499), output_type="ndarray"
    )
    if len(near):
        deltas = nearest_image_deltas(wrapped_orbit[near[:, 0]], wrapped_orbit[near[:, 1]], cell)
        for first, second in near[np.linalg.norm(deltas @ cell, axis=-1) <= match_tolerance_ang]:
            join(int(first), int(second))
    # One orbit of the hop operations at a time: a group's images of a member are its
    # whole orbit, so each member not yet reached starts the next class.
    rotations, translations = (np.asarray(array, dtype=float) for array in symmetry.operations)
    block = np.full(len(orbit), -1, dtype=int)
    for index in range(len(orbit)):
        if block[index] >= 0:
            continue
        images = lookup.indexes(rotations @ orbit[index] + translations)
        images = images[images >= 0]
        block[index] = index
        block[images] = index
        for image in images:
            join(index, int(image))
    # Moments that match only within the spin tolerance can keep operations that are
    # not a group: some member's images then leave its orbit, the classes are
    # ambiguous, and no counterpart is reported.
    if not _operations_keep_blocks(rotations, translations, orbit, block, lookup):
        return ()
    own = root(int(lookup.indexes(muon.reshape(1, 3))[0]))
    catalogued: list[np.ndarray] = []
    for structure in catalogue_structures:
        atoms = _structure_to_atoms(structure, require_muon=True)
        if np.allclose(atoms.cell.array, cell, atol=1e-3):
            catalogued.append(_drift_corrected_muon(pristine_structure, structure, atoms))
    to_catalogue = (
        np.linalg.norm(
            nearest_image_delta_matrix(orbit, np.asarray(catalogued), cell) @ cell, axis=-1
        ).min(axis=1)
        if catalogued
        else np.full(len(orbit), np.inf)
    )
    from_site = np.linalg.norm(nearest_image_delta_matrix([muon], orbit, cell)[0] @ cell, axis=-1)
    host_inverse = np.linalg.inv(np.asarray(pristine_structure.lattice_vectors, dtype=float))
    classes: dict[int, list[int]] = {}
    for index in range(len(orbit)):
        classes.setdefault(root(index), []).append(index)
    counterparts = []
    for members in (members for key, members in classes.items() if key != own):
        nearest = min(members, key=lambda index: (from_site[index], tuple(orbit[index])))
        wrapped = _wrap_unit(orbit[nearest])
        in_host = _wrap_unit(wrapped @ cell @ host_inverse)
        counterparts.append(
            MagneticCounterpart(
                position=(float(wrapped[0]), float(wrapped[1]), float(wrapped[2])),
                host_position=(float(in_host[0]), float(in_host[1]), float(in_host[2])),
                distance_ang=float(from_site[nearest]),
                in_catalogue=bool(np.any(to_catalogue[members] <= match_tolerance_ang)),
            )
        )
    return tuple(sorted(counterparts, key=lambda item: (item.distance_ang, item.position)))


def _operations_keep_blocks(
    rotations: np.ndarray,
    translations: np.ndarray,
    orbit: np.ndarray,
    block: np.ndarray,
    lookup: _PeriodicLookup,
    *,
    chunk: int = 256,
) -> bool:
    """Whether every operation maps each member of ``orbit`` into its own ``block``."""

    for start in range(0, len(orbit), chunk):
        members = np.arange(start, min(start + chunk, len(orbit)))
        images = np.einsum("oij,mj->moi", rotations, orbit[members]) + translations[None]
        found = lookup.indexes(images).reshape(len(members), len(rotations))
        own = np.broadcast_to(block[members][:, None], found.shape)
        if np.any((found >= 0) & (block[np.maximum(found, 0)] != own)):
            return False
    return True


def _distinct_images(operations: SymmetryOperations, position: np.ndarray, *, tol: float):
    """The images of ``position`` under ``operations``, one per position within ``tol``.

    Wrapped fractional coordinates, in operation order. A periodic KD-tree finds the
    coincident images, so memory grows with the number of operations, not its square.
    """

    rotations, translations = (np.asarray(array, dtype=float) for array in operations)
    images = _wrap_unit(rotations @ np.asarray(position, dtype=float) + translations)
    duplicate = np.zeros(len(images), dtype=bool)
    for first, second in cKDTree(images, boxsize=1.0).query_pairs(float(tol)):
        duplicate[max(first, second)] = True
    return images[~duplicate]


def cell_host_drift(pristine_structure: Structure, structure: Structure) -> np.ndarray:
    """The rigid drift of ``structure``'s host lattice against the pristine host.

    In ``structure``'s fractional coordinates, measured by
    :func:`mufinder.science.muon_distortion.rigid_host_drift_median_supercell_fractional`
    (the geometric median of the paired host ion displacements, which follows a rigid
    translation exactly, turns with the cell and ignores the ions the muon pushes).
    It is zero only when the host ions of the two structures cannot be paired; a
    median that cannot be found raises :class:`EnergyBarrierError`. Every Energy Barriers calculation that
    applies the pristine host's operations to a relaxed cell takes this drift out
    first: an operation ``(R, t)`` of the pristine host maps a position ``x`` of a
    cell drifted by ``d`` to ``R (x - d) + t + d``.
    """

    key = (_drift_cache_key(pristine_structure), _drift_cache_key(structure))
    cached = _CELL_DRIFT_CACHE.get(key)
    if cached is None:
        cached = rigid_host_drift_median_supercell_fractional(
            pristine_structure,
            structure,
            error=EnergyBarrierError,
            unpaired_drift=(0.0, 0.0, 0.0),
        )
        if len(_CELL_DRIFT_CACHE) >= _CELL_DRIFT_CACHE_SIZE:
            _CELL_DRIFT_CACHE.pop(next(iter(_CELL_DRIFT_CACHE)))
        _CELL_DRIFT_CACHE[key] = cached
    return np.asarray(cached, dtype=float)


#: Drifts measured by :func:`cell_host_drift`, keyed by both structures' geometry, so
#: a page refresh pairs each relaxed cell's host ions once however many hops share it.
_CELL_DRIFT_CACHE: dict[tuple[object, object], tuple[float, float, float]] = {}
_CELL_DRIFT_CACHE_SIZE = 256


def _drift_cache_key(structure: Structure) -> tuple[object, ...]:
    return (
        tuple(str(label) for label in structure.species),
        np.asarray(structure.lattice_vectors, dtype=float).tobytes(),
        np.asarray(structure.fractional_positions, dtype=float).tobytes(),
    )


def drift_free_muon_host_fractional(
    pristine_structure: Structure, structure: Structure
) -> tuple[float, float, float]:
    """``structure``'s muon with its cell's :func:`cell_host_drift` taken out.

    In the pristine host's fractional coordinates, wrapped into the unit cell.
    Raises :class:`EnergyBarrierError` when ``structure`` has no single muon.
    """

    muon_rows = [
        index for index, label in enumerate(structure.species) if is_muon_label(str(label))
    ]
    if len(muon_rows) != 1:
        raise EnergyBarrierError("The structure must contain exactly one muon.")
    muon = structure.fractional_positions[muon_rows[0]]
    detection = detect_supercell_matrix_from_lattices(
        pristine_structure.lattice_vectors, structure.lattice_vectors
    )
    if not detection.is_supercell:
        raise EnergyBarrierError("The structure's cell is not a supercell of the pristine host.")
    matrix = np.asarray(detection.matrix, dtype=float)
    free = (np.asarray(muon, dtype=float) - cell_host_drift(pristine_structure, structure)) @ matrix
    wrapped = wrap_fractional(free, snap_tolerance=1e-9)
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _operations_in_frame(operations: SymmetryOperations, drift: np.ndarray) -> SymmetryOperations:
    """``operations`` of the pristine host as they act in a frame drifted by ``drift``.

    ``(R, t)`` becomes ``(R, t + d - R d)``: the pristine operation applied with the
    drift taken out and put back.
    """

    rotations, translations = (np.asarray(array, dtype=float) for array in operations)
    shift = np.asarray(drift, dtype=float).reshape(3)
    return rotations, translations + shift - rotations @ shift


def _drift_corrected_muon(pristine_structure: Structure, structure: Structure, atoms: Atoms):
    """The muon of ``structure`` with any rigid drift of its host lattice removed."""

    return _wrap_unit(_single_muon_position(atoms) - cell_host_drift(pristine_structure, structure))


def _order_key(position: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """A wrapped fractional position rounded to 1e-6, to order positions free of round-off."""

    wrapped = np.mod(np.round(np.asarray(position, dtype=float).reshape(3), 6), 1.0) + 0.0
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _pair_orbit_classes(
    pair_starts: np.ndarray,
    pair_ends: np.ndarray,
    *,
    start_array: np.ndarray,
    end_array: np.ndarray,
    operations: SymmetryOperations,
    tol: float,
) -> list[int]:
    """Group candidate hops by pair orbit and return each hop's class.

    Hop ``k`` runs from ``start_array[pair_starts[k]]`` to the nearest image of
    ``end_array[pair_ends[k]]``. Taking the hops in order, each hop not yet classed
    opens a class holding every hop that an operation (R, t) maps it onto: its start
    and end are the images of the hop's start and end. An operation is an isometry
    of the lattice, so it maps a nearest-image hop onto a nearest-image hop and the
    two indexes identify the image hop. When the two orbits are one orbit, the
    reversed images join the class too. A class is numbered by its first hop.
    """

    rotations, translations = (np.asarray(array, dtype=float) for array in operations)
    start_lookup = _PeriodicLookup(start_array, tol=tol)
    end_lookup = _PeriodicLookup(end_array, tol=tol)

    pair_index = np.full((len(start_array), len(end_array)), -1, dtype=int)
    pair_index[pair_starts, pair_ends] = np.arange(len(pair_starts))

    # When both orbits are one orbit, a reversed hop (end -> start) is looked up as a
    # start -> end pair through these index maps.
    end_in_start = start_lookup.indexes(end_array)
    start_in_end = end_lookup.indexes(start_array)
    same_site = _orbits_coincide(start_array, end_array, tol=tol)

    def members(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        found = (starts >= 0) & (ends >= 0)
        targets = pair_index[starts[found], ends[found]]
        return targets[targets >= 0]

    classes = np.full(len(pair_starts), -1, dtype=int)
    for pair in range(len(pair_starts)):
        if classes[pair] >= 0:
            continue
        classes[pair] = pair
        image_starts = start_lookup.indexes(
            rotations @ start_array[pair_starts[pair]] + translations
        )
        image_ends = end_lookup.indexes(rotations @ end_array[pair_ends[pair]] + translations)
        targets = members(image_starts, image_ends)
        if same_site:
            reversed_starts = np.where(image_ends >= 0, end_in_start[image_ends], -1)
            reversed_ends = np.where(image_starts >= 0, start_in_end[image_starts], -1)
            targets = np.concatenate([targets, members(reversed_starts, reversed_ends)])
        targets = targets[classes[targets] < 0]
        classes[targets] = pair
    return [int(value) for value in classes]


def _orbits_coincide(start_array: np.ndarray, end_array: np.ndarray, *, tol: float) -> bool:
    """Return whether two orbits are one orbit, so a hop between them may be reversed."""

    if len(start_array) != len(end_array):
        return False
    return bool(np.all(_PeriodicLookup(start_array, tol=tol).indexes(end_array) >= 0)) and bool(
        np.all(_PeriodicLookup(end_array, tol=tol).indexes(start_array) >= 0)
    )


class _PeriodicLookup:
    """Find positions of one orbit by fractional distance, periodic in every axis."""

    def __init__(self, orbit: np.ndarray, *, tol: float, per_coordinate: bool = False) -> None:
        self._tree = cKDTree(_wrap_unit(orbit), boxsize=1.0)
        self._tol = float(tol)
        # Within ``tol`` in every coordinate, as :func:`_operation_onto` compares, rather
        # than within ``tol`` in distance.
        self._p = np.inf if per_coordinate else 2.0

    def indexes(self, positions: np.ndarray) -> np.ndarray:
        """Return the index of the orbit member within ``tol`` of each position, or ``-1``."""

        distances, indexes = self._tree.query(
            _wrap_unit(np.asarray(positions, dtype=float).reshape(-1, 3)),
            distance_upper_bound=self._tol,
            p=self._p,
        )
        return np.where(np.isfinite(distances), indexes, -1).astype(int)


def prepare_transition_state_structures(
    *,
    pristine_structure: Structure,
    reactant_structure: Structure,
    product_structure: Structure,
    reactant_anchor_fractional: Sequence[float],
    product_anchor_fractional: Sequence[float],
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> PreparedTransitionState:
    """Align reactant/product structures to one chosen path anchor pair.

    Each endpoint is moved onto its anchor by an operation of :func:`hop_symmetry_operations`
    for a muon in ``charge_state``. The anchors are in the reactant cell's frame, as
    :func:`enumerate_distinct_muon_paths` gives them. Each endpoint's operation is
    found with its own cell's rigid host drift removed (:func:`cell_host_drift`), and both
    are put in the reactant's frame, so the two endpoints' hosts differ only by the
    relaxations around the muon, never by a rigid shift.
    """

    reactant = _structure_to_atoms(reactant_structure, require_muon=True)
    product = _structure_to_atoms(product_structure, require_muon=True)

    _validate_transition_state_cells(reactant, product)
    pristine_supercell = _pristine_supercell(pristine_structure, reactant)

    reactant_target = np.asarray(
        tuple(float(value) for value in reactant_anchor_fractional), dtype=float
    )
    product_target = np.asarray(
        tuple(float(value) for value in product_anchor_fractional), dtype=float
    )
    if reactant_target.shape != (3,) or product_target.shape != (3,):
        raise EnergyBarrierError(
            "Transition-state anchor positions must contain exactly three fractional coordinates."
        )

    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    if symmetry is None:
        raise EnergyBarrierError(
            "Could not determine a symmetry operation for the selected transition-state path."
        )
    reactant_drift = cell_host_drift(pristine_structure, reactant_structure)
    aligned_reactant, aligned_product = (
        _transform_structure_by_symmetry(
            pristine_supercell,
            relaxed,
            _single_muon_position(relaxed),
            target,
            symmetry=symmetry,
            symprec=symprec,
            tol=tol,
            current_drift=drift,
            target_drift=reactant_drift,
        )
        for relaxed, target, drift in (
            (reactant, reactant_target, reactant_drift),
            (product, product_target, cell_host_drift(pristine_structure, product_structure)),
        )
    )

    _reorder_atoms_like(aligned_reactant, aligned_product)
    _minimise_displacements(aligned_reactant, aligned_product)

    return PreparedTransitionState(
        reactant=_atoms_to_structure(
            aligned_reactant, reactant_structure, origin="energy_barriers_transition_state"
        ),
        product=_atoms_to_structure(
            aligned_product, product_structure, origin="energy_barriers_transition_state"
        ),
    )


def _default_max_distance(
    pristine_supercell: Atoms,
    reactant_muon: np.ndarray,
    product_muon: np.ndarray,
    start_positions: tuple[tuple[float, float, float], ...],
    end_positions: tuple[tuple[float, float, float], ...],
) -> float:
    minima: list[float] = []
    for origin, destinations in ((reactant_muon, end_positions), (product_muon, start_positions)):
        if not destinations:
            continue
        lengths = nearest_image_distance_matrix(
            np.asarray(origin, dtype=float).reshape(1, 3),
            np.asarray(destinations, dtype=float),
            pristine_supercell.cell.array,
        )[0]
        lengths = lengths[lengths > 1e-12]
        if lengths.size:
            minima.append(float(lengths.min()))
    if not minima:
        raise EnergyBarrierError(
            "No distinct muon paths were found between the selected relaxed structures."
        )
    return 1.5 * max(minima)


def _validate_transition_state_cells(lhs: Atoms, rhs: Atoms) -> None:
    if len(lhs) != len(rhs):
        raise EnergyBarrierError(
            "Transition-state endpoints must contain the same number of atoms."
        )
    if list(lhs.numbers) != list(rhs.numbers):
        raise EnergyBarrierError(
            "Transition-state endpoints must contain atoms in matching species order."
        )
    if not np.allclose(lhs.cell.array, rhs.cell.array, atol=1e-8):
        raise EnergyBarrierError("Transition-state endpoints must share the same simulation cell.")


def hop_cartesian_vector(
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    lattice_vectors: Sequence[Sequence[float]],
) -> np.ndarray:
    """Return the hop from start to the nearest periodic image of end, in Å."""

    start = np.asarray(start_fractional, dtype=float).reshape(1, 3)
    end = np.asarray(end_fractional, dtype=float).reshape(1, 3)
    lattice = np.asarray(lattice_vectors, dtype=float)
    return nearest_image_delta_matrix(start, end, lattice)[0, 0] @ lattice


def site_image_rotation(
    *,
    pristine_structure: Structure,
    site_structure: Structure,
    image_cartesian: Sequence[float],
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol_ang: float = SITE_IMAGE_MATCH_TOLERANCE_ANG,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> np.ndarray:
    """Return the Cartesian rotation carrying a calculation of a site onto another image of it.

    ``site_structure`` is a calculation of one muon site, such as its phonon run, in a
    supercell of the host in the host's own orientation. ``image_cartesian`` is, in Å,
    where another structure of the same site holds its muon, such as the site's current
    relaxed cell; that position may be a different symmetry image of the site. The
    operation ``(R, t)`` of :func:`hop_symmetry_operations` for a muon in ``charge_state``, in
    ``site_structure``'s cell, that brings its muon nearest the image, within
    ``tol_ang``, relates the two. The result is ``C = L^T R L^-T``, with ``L`` the
    cell's lattice vectors as rows: ``C d`` is a vector ``d`` of the calculation as it
    lies at the image. Operations that bring the muon onto the same image differ by one
    of the site's own symmetries, which leave the site's properties unchanged.

    Raises :class:`EnergyBarrierError` when no operation brings the muon within
    ``tol_ang`` of the image, when ``site_structure``'s cell is not a supercell of the
    host, or when the host symmetry cannot be found.
    """

    site = _structure_to_atoms(site_structure, require_muon=True)
    pristine_supercell = _pristine_supercell(pristine_structure, site)
    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    if symmetry is None:
        raise EnergyBarrierError("Could not determine the host symmetry for the site.")
    operations = symmetry.operations
    image = np.asarray(tuple(float(value) for value in image_cartesian), dtype=float)
    if image.shape != (3,):
        raise EnergyBarrierError("A muon position needs three Cartesian components.")
    rotations, translations = (np.asarray(array, dtype=float) for array in operations)
    lattice = np.asarray(site.cell.array, dtype=float)
    images = rotations @ _single_muon_position(site) + translations
    image_fractional = cartesian_to_fractional(image, lattice, error=EnergyBarrierError)
    distances = np.linalg.norm(
        nearest_image_delta_matrix(image_fractional.reshape(1, 3), images, lattice)[0] @ lattice,
        axis=1,
    )
    nearest = int(np.argmin(distances))
    if distances[nearest] > tol_ang:
        raise EnergyBarrierError(SITE_IMAGE_MISMATCH_MESSAGE)
    lattice_columns = lattice.T
    return lattice_columns @ rotations[nearest] @ np.linalg.inv(lattice_columns)


def hop_direction_label(
    hop_cartesian: Sequence[float],
    reference_lattice: Sequence[Sequence[float]],
    *,
    either_sense: bool = False,
) -> str:
    """Name a hop's direction in the axes of ``reference_lattice``.

    The result is ``"along c"`` for a hop along one axis and ``"along [1 -1 0]"``
    otherwise, with the smallest integers when the components are close to a
    simple ratio and the components scaled to a largest value of 1 when they are
    not. ``either_sense`` gives a hop and its reverse one name, which suits a hop
    between copies of one site.
    """

    components = np.asarray(hop_cartesian, dtype=float) @ np.linalg.inv(
        np.asarray(reference_lattice, dtype=float)
    )
    largest = float(np.max(np.abs(components)))
    if largest <= 0.0:
        return ""
    scaled = components / largest
    scaled[np.abs(scaled) < _DIRECTION_TOLERANCE] = 0.0
    if either_sense and scaled[np.flatnonzero(scaled)[0]] < 0.0:
        scaled = -scaled
    if np.count_nonzero(scaled) == 1:
        axis = int(np.flatnonzero(scaled)[0])
        return f"along {'-' if scaled[axis] < 0.0 else ''}{'abc'[axis]}"
    for multiplier in range(1, _DIRECTION_MAX_INDEX + 1):
        multiples = scaled * multiplier
        if np.all(np.abs(multiples - np.rint(multiples)) < _DIRECTION_TOLERANCE * multiplier):
            indexes = [int(value) for value in np.rint(multiples)]
            return f"along [{' '.join(str(index) for index in indexes)}]"
    return f"along [{' '.join(f'{value:.2g}' for value in scaled)}]"


def unwrapped_track(
    fractional_positions: Sequence[Sequence[float]], lattice_vectors: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Return one atom's fractional positions through a band, unwrapped along it.

    Each position is moved to the periodic image nearest the one before it, found
    with the lattice metric (:func:`nearest_image_delta`), so the track does not jump
    across the cell where the band crosses a cell boundary. The first position stays
    where it is.
    """

    track: list[list[float]] = []
    for position in fractional_positions:
        fractional = [float(value) for value in position]
        if track:
            previous = track[-1]
            delta = nearest_image_delta(fractional, previous, lattice_vectors)
            fractional = [p + d for p, d in zip(previous, delta, strict=True)]
        track.append(fractional)
    return track


def periodic_images_near_path(
    fractional_positions: Sequence[Sequence[float]],
    lattice_vectors: Sequence[Sequence[float]],
    path_cartesian: Sequence[Sequence[float]],
    radius_ang: float,
) -> list[tuple[int, tuple[int, int, int]]]:
    """Return every periodic image of the atoms within ``radius_ang`` of a finite path.

    The path is the polyline through ``path_cartesian`` (Å), taken as given: a
    hop's unwrapped endpoints, through its saddle, or a band's unwrapped muon
    track. Each image is ``(atom index, lattice translation)``: the atom drawn at
    ``(fractional_positions[index] + translation) @ lattice_vectors``, which may lie
    outside the cell. An image is listed when its least distance to any segment of
    the path is at most ``radius_ang``, so an atom can be listed at several images
    when the radius reaches across the cell; each image is one distinct position and
    is listed once. A single point is a path of no length. The images come sorted by
    atom index, then translation; no path, no atom or a negative radius gives none.
    Raises :class:`EnergyBarrierError` when the lattice is not three independent
    vectors.
    """

    radius = float(radius_ang)
    lattice = lattice_matrix(lattice_vectors, error=EnergyBarrierError)
    fractional = np.asarray(fractional_positions, dtype=float).reshape(-1, 3)
    return sorted(_images_near_path(fractional, lattice, path_cartesian, radius, len(fractional)))


def _images_near_path(
    fractional: np.ndarray,
    lattice: np.ndarray,
    path_cartesian: Sequence[Sequence[float]],
    radius: float,
    atom_count: int,
) -> set[tuple[int, tuple[int, int, int]]]:
    """The ``(atom, translation)`` images of ``fractional`` within ``radius`` of the path.

    Row ``r`` of ``fractional`` is atom ``r % atom_count``, so a band's frames,
    stacked, are searched together and an image near the path in several frames is
    listed once.

    Rows and translations are searched in passes of at most
    ``_IMAGE_SEARCH_PASS`` candidate images, so the memory held stays bounded in
    any cell however skew, and only candidates inside the path's box grown by the
    radius reach the exact distance.
    """

    path = np.asarray(path_cartesian, dtype=float).reshape(-1, 3)
    if (
        not len(fractional)
        or not len(path)
        or not math.isfinite(radius)
        or radius < 0.0
        or not np.isfinite(path).all()
    ):
        return set()
    # Every point within the radius lies in the path's box grown by the radius (and
    # the distance test's tolerance); the box's corners in fractional coordinates
    # bound the translations worth testing, in any cell however skew.
    low = path.min(axis=0) - radius - _IMAGE_DISTANCE_TOLERANCE_ANG
    high = path.max(axis=0) + radius + _IMAGE_DISTANCE_TOLERANCE_ANG
    corners = np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    )
    corner_fractional = cartesian_to_fractional(corners, lattice, error=EnergyBarrierError)
    least = corner_fractional.min(axis=0)
    most = corner_fractional.max(axis=0)
    first = np.ceil(least[None, :] - fractional - 1e-9).astype(int)
    last = np.floor(most[None, :] - fractional + 1e-9).astype(int)
    spans = np.maximum(last - first + 1, 0).max(axis=0)
    if np.any(spans <= 0):
        return set()
    step_count = int(np.prod(spans))
    steps_per_pass = min(step_count, _IMAGE_SEARCH_PASS)
    rows_per_pass = max(1, _IMAGE_SEARCH_PASS // steps_per_pass)
    found: set[tuple[int, tuple[int, int, int]]] = set()
    for step_start in range(0, step_count, steps_per_pass):
        indexes = np.arange(step_start, min(step_start + steps_per_pass, step_count))
        steps = np.stack(np.unravel_index(indexes, tuple(int(span) for span in spans)), axis=-1)
        for row_start in range(0, len(fractional), rows_per_pass):
            block = slice(row_start, row_start + rows_per_pass)
            translations = first[block, None, :] + steps[None, :, :]
            rows, columns = np.nonzero(np.all(translations <= last[block, None, :], axis=-1))
            if not len(rows):
                continue
            images = translations[rows, columns]
            rows = rows + row_start
            points = (fractional[rows] + images) @ lattice
            boxed = np.all((points >= low) & (points <= high), axis=1)
            rows, images, points = rows[boxed], images[boxed], points[boxed]
            near = _distances_to_polyline(points, path) <= radius + _IMAGE_DISTANCE_TOLERANCE_ANG
            found.update(
                (row % atom_count, (t[0], t[1], t[2]))
                for row, t in zip(rows[near].tolist(), images[near].tolist(), strict=True)
            )
    return found


def periodic_images_near_band(
    frames: Sequence[Sequence[Sequence[float]]],
    lattice_vectors: Sequence[Sequence[float]],
    path_cartesian: Sequence[Sequence[float]],
    radius_ang: float,
) -> list[tuple[int, tuple[int, int, int]]]:
    """Return the images :func:`periodic_images_near_path` finds in any frame of a band.

    ``frames`` are the band's images, each the atoms' fractional positions in one
    order and one cell; an atom image is listed when it comes within ``radius_ang``
    of the path in at least one frame, so stepping the band keeps one set of atoms.
    """

    stacked = [np.asarray(frame, dtype=float).reshape(-1, 3) for frame in frames]
    if not stacked:
        return []
    count = len(stacked[0])
    if any(len(frame) != count for frame in stacked):
        found: set[tuple[int, tuple[int, int, int]]] = set()
        for frame in stacked:
            found.update(
                periodic_images_near_path(frame, lattice_vectors, path_cartesian, radius_ang)
            )
        return sorted(found)
    # Every frame's atoms searched together; the coordinates of a band are small.
    lattice = lattice_matrix(lattice_vectors, error=EnergyBarrierError)
    return sorted(
        _images_near_path(
            np.concatenate(stacked), lattice, path_cartesian, float(radius_ang), count
        )
    )


def _distances_to_polyline(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Each point's least Cartesian distance to the polyline through ``path``."""

    if len(path) == 1:
        return np.linalg.norm(points - path[0], axis=1)
    least = np.full(len(points), np.inf)
    for start, end in zip(path[:-1], path[1:], strict=True):
        segment = end - start
        length_squared = float(segment @ segment)
        if length_squared <= 1e-24:
            nearest = np.broadcast_to(start, points.shape)
        else:
            along = np.clip((points - start) @ segment / length_squared, 0.0, 1.0)
            nearest = start + along[:, None] * segment
        least = np.minimum(least, np.linalg.norm(points - nearest, axis=1))
    return least


def unwrapped_frames(
    frames: Sequence[Sequence[Sequence[float]]], lattice_vectors: Sequence[Sequence[float]]
) -> list[list[list[float]]]:
    """Return a band's frames with every atom unwrapped along the band.

    Frame by frame, each atom moves to its periodic image nearest where it was in
    the frame before, as :func:`unwrapped_track` moves one atom; the first frame
    stays as it is. Every frame lists the same atoms in the same order.
    """

    unwrapped: list[list[list[float]]] = []
    previous: np.ndarray | None = None
    for frame in frames:
        current = np.asarray(frame, dtype=float).reshape(-1, 3)
        if previous is not None:
            current = previous + nearest_image_deltas(previous, current, lattice_vectors)
        unwrapped.append(current.tolist())
        previous = current
    return unwrapped


def band_distances_ang(images: Sequence[TransitionStateImage]) -> list[float]:
    """Return each image's cumulative distance along a band from its first image, in Å.

    A band is a path through the positions of all its atoms together, so each step
    is the Euclidean norm over every atom of its displacement to the nearest periodic
    image in the next image. This is the length CASTEP normalises its reaction
    coordinate by, so the result divided by its last value is that coordinate. It is
    longer than the path of the muon alone, because the host atoms move too.

    Raises :class:`EnergyBarrierError` when the images do not share a cell and an
    ordered list of species, since no such distance exists between them.
    """

    if not images:
        return []
    first = images[0]
    lattice = np.asarray(first.lattice_vectors, dtype=float)
    distances = [0.0]
    for previous, image in zip(images, images[1:]):
        if image.species != first.species:
            raise EnergyBarrierError(
                "The band's images must hold the same atoms in the same order."
            )
        if not np.allclose(image.lattice_vectors, lattice, rtol=0.0, atol=_BAND_CELL_TOLERANCE_ANG):
            raise EnergyBarrierError("The band's images must share the same simulation cell.")
        displacements = fractional_to_cartesian(
            nearest_image_deltas(
                cartesian_to_fractional(
                    previous.cartesian_positions, lattice, error=EnergyBarrierError
                ),
                cartesian_to_fractional(
                    image.cartesian_positions, lattice, error=EnergyBarrierError
                ),
                lattice,
            ),
            lattice,
        )
        distances.append(distances[-1] + float(np.linalg.norm(displacements)))
    return distances


def _wrapped_fractional_delta(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    return ((delta + 0.5) % 1.0) - 0.5


def _structure_to_atoms(structure: Structure, *, require_muon: bool) -> Atoms:
    atoms = structure_to_ase_atoms(
        structure,
        sanitize_symbols=True,
        record_species_labels=True,
        error=EnergyBarrierError,
    )
    atoms.info["mufinder_original_fractional"] = [
        [float(component) for component in row] for row in structure.fractional_positions
    ]
    labels = atoms.info["mufinder_species_labels"]
    spins = collinear_spins_from_structure(structure)
    if spins is not None and len(spins) == len(labels):
        atoms.info["mufinder_atomic_spins"] = [float(value) for value in spins]
        atoms.set_initial_magnetic_moments([float(value) for value in spins])
    if require_muon and sum(1 for label in labels if is_muon_label(label)) != 1:
        raise EnergyBarrierError(
            "Transition-state endpoint structures must contain exactly one muon."
        )
    return atoms


def _atoms_to_structure(
    atoms: Atoms,
    template: Structure,
    *,
    origin: str,
    wrap: bool = True,
) -> Structure:
    labels = atoms.info.get("mufinder_species_labels")
    if not isinstance(labels, list) or len(labels) != len(atoms):
        labels = [str(symbol) for symbol in atoms.get_chemical_symbols()]
    result = Structure(
        label=template.label,
        origin=origin,
        lattice_vectors=[
            [float(component) for component in row] for row in atoms.cell.array.tolist()
        ],
        species=[str(label) for label in labels],
        fractional_positions=[
            [float(component) for component in row]
            for row in atoms.get_scaled_positions(wrap=wrap).tolist()
        ],
        source_file=template.source_file,
        parent_structure_id=template.parent_structure_id,
        properties=copy.deepcopy(dict(template.properties)),
    )
    spins = atoms.info.get("mufinder_atomic_spins")
    if isinstance(spins, list) and len(spins) == len(labels):
        result.properties["atomic_spins"] = [float(value) for value in spins]
    return result


def _raw_fractional_positions(atoms: Atoms) -> np.ndarray:
    """Return original fractional positions when preserved, avoiding ASE Cartesian round-trip noise."""

    stored = atoms.info.get("mufinder_original_fractional")
    if isinstance(stored, list) and len(stored) == len(atoms):
        return np.asarray(stored, dtype=float).reshape(-1, 3)
    return np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float).reshape(-1, 3)


def _unwrapped_endpoint_pair(
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    *,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    already_unwrapped: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(r_frac, p_frac, muon_index)`` preserving the explicit unwrapped muon hop.

    Host atoms are unwrapped to their nearest periodic image between reactant and
    product, while the muon follows the exact unwrapped displacement ``(f_start, f_end)``
    (preserving explicit multi-cell hops and half-cell ties). With
    ``already_unwrapped`` the given ends are that pair and are used as they are.
    """

    cell = np.asarray(reactant_atoms.cell.array, dtype=float)
    muon_index = _muon_index(reactant_atoms)
    r_raw = _raw_fractional_positions(reactant_atoms)
    p_raw = _raw_fractional_positions(product_atoms)
    r_frac = reactant_atoms.get_scaled_positions(wrap=True)
    p_frac = r_frac + nearest_image_deltas(
        r_frac, product_atoms.get_scaled_positions(wrap=True), cell
    )
    raw_start = r_raw[muon_index] if start_fractional is None else start_fractional
    raw_end = p_raw[muon_index] if end_fractional is None else end_fractional
    if already_unwrapped:
        f_start = np.asarray(raw_start, dtype=float).reshape(3)
        f_end = np.asarray(raw_end, dtype=float).reshape(3)
    else:
        f_start, f_end = _unwrapped_hop_endpoints(raw_start, raw_end, cell)
    r_frac[muon_index] = f_start
    p_frac[muon_index] = f_end
    return r_frac, p_frac, muon_index


def _idpp_intermediate_atoms(
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    *,
    label: str,
    r_frac: np.ndarray,
    p_frac: np.ndarray,
) -> Atoms:
    central, _fell_back = _idpp_intermediate_atoms_and_fallback(
        reactant_atoms, product_atoms, label=label, r_frac=r_frac, p_frac=p_frac
    )
    return central


def _idpp_intermediate_atoms_and_fallback(
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    *,
    label: str,
    r_frac: np.ndarray,
    p_frac: np.ndarray,
) -> tuple[Atoms, bool]:
    """The IDPP central image, and whether it fell back to the linear midpoint."""

    linear = reactant_atoms.copy()
    linear.set_scaled_positions(0.5 * (r_frac + p_frac))
    central = linear
    try:
        idpp = _idpp_central_image(reactant_atoms, product_atoms, r_frac=r_frac, p_frac=p_frac)
        idpp_clearance = _muon_host_clearance(idpp)
        linear_clearance = _muon_host_clearance(linear)
        if idpp_clearance + _IDPP_CLEARANCE_MARGIN_ANG >= linear_clearance:
            central = idpp
        else:
            _LOGGER.warning(
                "IDPP intermediate for %r reduced the muon-host clearance "
                "(%.3f < %.3f A); using the linear midpoint instead.",
                label,
                idpp_clearance,
                linear_clearance,
            )
    except Exception:  # noqa: BLE001 - seeding is a heuristic; never block job generation
        _LOGGER.warning(
            "IDPP seeding failed for %r; falling back to the linear midpoint.",
            label,
            exc_info=True,
        )
        central = linear
    return central, central is linear


def idpp_intermediate_structure(
    reactant: Structure,
    product: Structure,
    *,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
) -> Structure:
    """Return the central NEB image for a reactant->product muon hop, seeded by IDPP.

    A CASTEP NEB job takes a single INTERMEDIATE structure besides the two endpoints, and this
    image becomes it. A plain linear midpoint can drop the muon onto a host
    atom (huge initial forces / non-convergence). IDPP (Smidstrup et al., J. Chem. Phys. 140,
    214106 (2014)) interpolates the pairwise distance matrix instead, bowing the muon around
    obstacles; we optimise a small band and return its central image. When ``start_fractional``
    and ``end_fractional`` (or unwrapped endpoint muon coordinates) specify an explicit hop
    chord, the initial band follows that unwrapped displacement instead of collapsing to the
    shortest periodic image. On any failure -- or if the optimiser somehow worsens the muon's
    clearance -- we fall back to the linear midpoint so job generation never blocks. Both
    fall-backs log a warning, because a silent degradation to the linear midpoint reintroduces
    exactly the muon-on-host overlap IDPP prevents.
    """

    reactant_atoms = _structure_to_atoms(reactant, require_muon=True)
    product_atoms = _structure_to_atoms(product, require_muon=True)
    _validate_transition_state_cells(reactant_atoms, product_atoms)
    r_frac, p_frac, muon_idx = _unwrapped_endpoint_pair(
        reactant_atoms,
        product_atoms,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
    )
    r_raw_muon = _raw_fractional_positions(reactant_atoms)[muon_idx]
    p_raw_muon = _raw_fractional_positions(product_atoms)[muon_idx]
    preserve_unwrapped = (
        start_fractional is not None
        or end_fractional is not None
        or _is_explicit_periodic_image(r_raw_muon)
        or _is_explicit_periodic_image(p_raw_muon)
    )
    central = _idpp_intermediate_atoms(
        reactant_atoms, product_atoms, label=reactant.label, r_frac=r_frac, p_frac=p_frac
    )
    return _atoms_to_structure(
        central,
        template=reactant,
        origin="energy_barriers_neb_intermediate",
        wrap=not preserve_unwrapped,
    )


def _linear_midpoint_atoms(reactant_atoms: Atoms, product_atoms: Atoms) -> Atoms:
    r_frac, p_frac, _muon_index = _unwrapped_endpoint_pair(reactant_atoms, product_atoms)
    midpoint = reactant_atoms.copy()
    midpoint.set_scaled_positions(0.5 * (r_frac + p_frac))
    return midpoint


def _idpp_central_image(
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    *,
    r_frac: np.ndarray | None = None,
    p_frac: np.ndarray | None = None,
) -> Atoms:
    # The band size is decoupled from CASTEP's image count (TSSEARCH_MAX_PATH_POINTS): CASTEP
    # consumes only the single central image and re-interpolates each half-band, so this controls
    # the IDPP optimisation quality, not the eventual NEB resolution. Odd so an exact rc=0.5 image
    # exists.
    images_count = max(5, int(_IDPP_BAND_IMAGES))
    if images_count % 2 == 0:
        images_count += 1
    if r_frac is None or p_frac is None:
        r_frac, p_frac, _muon_index = _unwrapped_endpoint_pair(reactant_atoms, product_atoms)
    images = [reactant_atoms.copy() for _ in range(images_count)]
    images[-1] = product_atoms.copy()
    for index in range(images_count):
        alpha = float(index) / float(images_count - 1)
        images[index].set_scaled_positions((1.0 - alpha) * r_frac + alpha * p_frac)
    # 'improvedtangent' is ASE's recommended (and default-pending) tangent estimator; set it
    # explicitly to silence the deprecation warning and get a better-behaved IDPP optimisation.
    neb = NEB(images, method="improvedtangent")
    # Refine with IDPP; traj=None/log=None suppress the idpp.traj/idpp.log files ASE writes by default.
    idpp_interpolate(neb, traj=None, log=None, mic=True)
    return images[images_count // 2]


def _muon_host_clearance(atoms: Atoms) -> float:
    muon = _muon_index(atoms)
    frac = atoms.get_scaled_positions(wrap=True)
    distances = nearest_image_distance_matrix(
        frac[muon : muon + 1], np.delete(frac, muon, axis=0), atoms.cell.array
    )[0]
    # A muon-only cell has no host atoms to collide with -> infinite clearance.
    return float(distances.min()) if distances.size else float("inf")


def _single_muon_position(atoms: Atoms) -> np.ndarray:
    labels = atoms.info.get("mufinder_species_labels", atoms.get_chemical_symbols())
    muon_indices = [index for index, label in enumerate(labels) if is_muon_label(str(label))]
    if len(muon_indices) != 1:
        raise EnergyBarrierError(
            "Transition-state endpoint structures must contain exactly one muon."
        )
    return np.asarray(atoms.get_scaled_positions(wrap=True)[muon_indices[0]], dtype=float)


def _apply_symmetry_operation(
    positions: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    return (np.asarray(positions, dtype=float) @ np.asarray(rotation, dtype=float).T) + np.asarray(
        translation, dtype=float
    )


def _symmetry_equivalent_muon_positions(
    operations: SymmetryOperations,
    muon_position: np.ndarray,
    *,
    tol: float,
) -> tuple[tuple[float, float, float], ...]:
    orbit = symmetry_orbit(muon_position, operations, lattice_vectors=None, tolerance=tol)
    return tuple((float(x), float(y), float(z)) for x, y, z in orbit)


def _crystal_operations(structure: Atoms, *, symprec: float) -> SymmetryOperations | None:
    """Return the supercell's crystal operations, from atomic numbers alone."""

    return symmetry_operations(
        (structure.cell.array, structure.get_scaled_positions(), structure.numbers),
        symprec=float(symprec),
    )


def _hop_symmetry(
    structure: Atoms,
    *,
    symprec: float,
    charge_state: str | None,
) -> SpinSymmetry | None:
    """Return the operations of the pristine supercell ``structure`` for ``charge_state``.

    The spins are those :func:`_pristine_supercell` stores under
    ``_PATH_SYMMETRY_SPINS``; :func:`mufinder.science.spin_symmetry.spin_symmetry`
    applies the policy.
    """

    spins = structure.info.get(_PATH_SYMMETRY_SPINS)
    return spin_symmetry(
        (structure.cell.array, structure.get_scaled_positions(), structure.numbers),
        spins if isinstance(spins, list) else None,
        charge_state=charge_state,
        symprec=symprec,
        unusable_spins=str(structure.info.get(_PATH_SYMMETRY_UNUSABLE_SPINS, "")),
    )


def _collinear_host_spins(structure: Structure) -> list[float] | None:
    """Return the host's collinear per-atom spins when they define a nonzero magnetic order."""

    spins = collinear_spins_from_structure(structure)
    if spins is None or not has_nonzero_spins(spins):
        return None
    return spins


def _unusable_host_spins(structure: Structure) -> str:
    """Why the host has spins that cannot be used, or ``""`` when it has none to use."""

    return {
        NON_COLLINEAR_SPIN_DATA: NON_COLLINEAR_SPINS,
        MISMATCHED_SPIN_DATA: MISMATCHED_SPINS,
    }.get(unusable_spin_data(structure), "")


def _pristine_supercell(pristine_structure: Structure, target: Atoms) -> Atoms:
    """Return the pristine host expanded to ``target``'s cell.

    With collinear host spins the expansion is
    :func:`mufinder.science.supercell.build_supercell_structure`, the one the
    workflows build their supercells with, so the spins follow the host's
    propagation vector; they are stored under ``_PATH_SYMMETRY_SPINS`` for
    :func:`_hop_symmetry`.
    """

    pristine = _structure_to_atoms(pristine_structure, require_muon=False)
    spins = _collinear_host_spins(pristine_structure)
    if spins is None:
        supercell = _make_supercell_like(pristine, target)
        reason = _unusable_host_spins(pristine_structure)
        if reason:
            supercell.info[_PATH_SYMMETRY_UNUSABLE_SPINS] = reason
        return supercell
    element_host = Structure(
        label=pristine_structure.label,
        lattice_vectors=pristine.cell.array.tolist(),
        species=list(pristine.get_chemical_symbols()),
        fractional_positions=pristine.get_scaled_positions(wrap=False).tolist(),
    )
    try:
        expanded, expanded_spins = build_supercell_structure(
            element_host,
            _supercell_matrix_like(pristine, target).tolist(),
            atomic_spins=spins,
            propagation_vector=list(propagation_vector_from_structure(pristine_structure)),
        )
    except ValueError as exc:
        raise EnergyBarrierError(
            "Could not construct a pristine supercell matching the relaxed endpoint cell."
        ) from exc
    supercell = _structure_to_atoms(expanded, require_muon=False)
    supercell.info[_PATH_SYMMETRY_SPINS] = [float(value) for value in expanded_spins]
    return supercell


def _supercell_matrix_like(pristine: Atoms, target: Atoms) -> np.ndarray:
    matrix = np.rint(target.cell.array @ np.linalg.inv(pristine.cell.array)).astype(int)
    if not np.allclose(matrix @ pristine.cell.array, target.cell.array, atol=1e-6):
        raise EnergyBarrierError(
            "Could not construct a pristine supercell matching the relaxed endpoint cell."
        )
    return matrix


def _make_supercell_like(pristine: Atoms, target: Atoms) -> Atoms:
    return make_supercell(pristine, _supercell_matrix_like(pristine, target))


def _operation_onto(
    operations: SymmetryOperations, current: np.ndarray, target: np.ndarray, *, tol: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the first operation mapping ``current`` onto ``target`` (periodically), or ``None``."""

    for rotation, translation in zip(*operations, strict=True):
        transformed = _apply_symmetry_operation(current.reshape(1, 3), rotation, translation)
        if np.allclose(_wrapped_fractional_delta(transformed.reshape(3), target), 0.0, atol=tol):
            return np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float)
    return None


def _pristine_supercell_for_target(
    pristine_structure: Structure,
    target_cell_structure: Structure,
) -> Atoms:
    """Build the pristine host supercell matching ``target_cell_structure`` (tolerating small strain)."""

    target_atoms = _structure_to_atoms(target_cell_structure, require_muon=False)
    try:
        return _pristine_supercell(pristine_structure, target_atoms)
    except EnergyBarrierError:
        pristine_atoms = _structure_to_atoms(pristine_structure, require_muon=False)
        try:
            raw_matrix = target_atoms.cell.array @ np.linalg.inv(pristine_atoms.cell.array)
        except np.linalg.LinAlgError as exc:
            raise EnergyBarrierError(
                "Could not construct a pristine supercell matching the target cell."
            ) from exc
        rounded = np.rint(raw_matrix).astype(int)
        if abs(float(np.linalg.det(rounded))) < 0.5 or not np.allclose(
            raw_matrix, rounded, atol=2e-2
        ):
            raise
        exact_cell = rounded @ pristine_atoms.cell.array
        scaled_target = target_atoms.copy()
        scaled_target.set_cell(exact_cell, scale_atoms=True)
        return _pristine_supercell(pristine_structure, scaled_target)


def nearest_symmetry_image(
    pristine_structure: Structure,
    target_cell_structure: Structure,
    seed_fractional: Sequence[float] | np.ndarray,
    target_fractional: Sequence[float] | np.ndarray,
    *,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unwrapped_position, fractional_rotation)`` mapping ``seed_fractional`` nearest ``target_fractional``.

    The operations are those of :func:`hop_symmetry_operations` for a muon in ``charge_state``,
    computed on the **pristine** supercell matching ``target_cell_structure``.
    ``seed_fractional`` is a position free of rigid host drift, in the pristine frame;
    ``target_fractional`` and the returned position are in ``target_cell_structure``'s
    frame, the pristine host moved by that cell's rigid host drift
    (:func:`cell_host_drift`), which is the only thing read from its atoms. Ties within
    ``1e-6`` Å prefer pure translations (``R = I``) so eigenvectors are never rotated
    needlessly.
    """

    pristine_supercell = _pristine_supercell_for_target(pristine_structure, target_cell_structure)
    lattice = np.asarray(pristine_supercell.cell.array, dtype=float)
    frame_drift = cell_host_drift(pristine_structure, target_cell_structure)

    seed_wrapped = _wrap_unit(np.asarray(seed_fractional, dtype=float).reshape(3) + frame_drift)
    target = np.asarray(target_fractional, dtype=float).reshape(3)
    if not (np.all(np.isfinite(seed_wrapped)) and np.all(np.isfinite(target))):
        raise EnergyBarrierError("Fractional coordinates must be finite 3-vectors.")

    # Check identity first so a point already sitting on target never rotates needlessly.
    id_delta = np.asarray(nearest_image_delta(seed_wrapped, target, lattice), dtype=float)
    best_dist = float(np.linalg.norm(id_delta @ lattice))
    best_pos = target + id_delta
    best_rot = np.eye(3, dtype=float)
    if best_dist <= 1e-4:
        return best_pos, best_rot

    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    if symmetry is None:
        return best_pos, best_rot

    rotations, translations = symmetry.operations
    best_is_translation = True
    for rotation, translation in zip(
        *_operations_in_frame((rotations, translations), frame_drift), strict=True
    ):
        rot_arr = np.asarray(rotation, dtype=float)
        trans_arr = np.asarray(translation, dtype=float)
        image = _wrap_unit(rot_arr @ seed_wrapped + trans_arr)
        delta = np.asarray(nearest_image_delta(image, target, lattice), dtype=float)
        dist = float(np.linalg.norm(delta @ lattice))
        is_translation = bool(np.allclose(rot_arr, np.eye(3), atol=1e-6))
        if dist < best_dist - 1e-6 or (
            abs(dist - best_dist) <= 1e-6 and is_translation and not best_is_translation
        ):
            best_dist = dist
            best_pos = target + delta
            best_rot = rot_arr
            best_is_translation = is_translation
    return best_pos, best_rot


def _transform_structure_by_symmetry(
    pristine: Atoms,
    relaxed: Atoms,
    current_muon: np.ndarray,
    target_muon: np.ndarray,
    *,
    symmetry: SpinSymmetry,
    symprec: float,
    tol: float,
    current_drift: np.ndarray,
    target_drift: np.ndarray,
) -> Atoms:
    """``relaxed`` moved by the operation that maps its muon onto ``target_muon``.

    The operation is found in the pristine frame: ``current_muon`` with
    ``current_drift`` (``relaxed``'s rigid host drift) removed is mapped onto
    ``target_muon`` with ``target_drift`` (that of the frame ``target_muon`` is in)
    removed. Every atom keeps its displacement from the muon, turned by the
    operation's rotation, so the result's host is in the target's frame.
    """

    target_wrapped = np.mod(target_muon, 1.0)
    current_pristine = _wrap_unit(np.asarray(current_muon, dtype=float) - current_drift)
    target_pristine = _wrap_unit(target_wrapped - target_drift)
    operation = _operation_onto(symmetry.operations, current_pristine, target_pristine, tol=tol)
    if operation is None:
        if symmetry.policy is SpinSymmetryPolicy.KEEP_SPINS:
            # Only to say why: would a positive muon's operations have reached it?
            with_reversal = _hop_symmetry(
                pristine, symprec=symprec, charge_state=POSITIVE_MUON_CHARGE_STATE
            )
            if with_reversal is not None and _operation_onto(
                with_reversal.operations, current_pristine, target_pristine, tol=tol
            ):
                raise EnergyBarrierError(
                    "Selected path endpoint is related to the relaxed muon position only by a "
                    "spin-flipping operation, which muonium may not use. Add hops again to list "
                    "muonium's hops, or relax that site separately and choose it as the endpoint."
                )
        crystal = _crystal_operations(pristine, symprec=symprec)
        if crystal is not None and _operation_onto(
            crystal, current_pristine, target_pristine, tol=tol
        ):
            raise EnergyBarrierError(
                "Selected path endpoint is related to the relaxed muon position only by "
                "operations that change the host's magnetic order; relax that site "
                "separately and choose it as the endpoint."
            )
        raise EnergyBarrierError(
            "Selected path endpoint is not symmetry-equivalent to the relaxed muon position."
        )
    rotation, translation = operation

    muon_index = _muon_index(relaxed)
    positions = relaxed.get_scaled_positions(wrap=True)
    current_wrapped = np.mod(current_muon, 1.0)
    displacements = nearest_image_deltas(
        np.broadcast_to(current_wrapped, positions.shape), positions, relaxed.cell.array
    )
    displacements[muon_index] = 0.0

    transformed = relaxed.copy()
    new_positions = np.zeros_like(positions)
    transformed_displacements = _apply_symmetry_operation(
        displacements, rotation, np.zeros(3, dtype=float)
    )
    for index in range(len(positions)):
        if index == muon_index:
            new_positions[index] = target_wrapped
            continue
        new_positions[index] = target_wrapped + transformed_displacements[index]
    transformed.set_scaled_positions(new_positions)
    return transformed


def _muon_index(atoms: Atoms) -> int:
    labels = atoms.info.get("mufinder_species_labels", atoms.get_chemical_symbols())
    matches = [index for index, label in enumerate(labels) if is_muon_label(str(label))]
    if len(matches) != 1:
        raise EnergyBarrierError(
            "Transition-state endpoint structures must contain exactly one muon."
        )
    return int(matches[0])


def _reorder_atoms_like(reference: Atoms, target: Atoms) -> None:
    reference_positions = reference.get_scaled_positions(wrap=True)
    target_positions = target.get_scaled_positions(wrap=True)
    reference_numbers = np.asarray(reference.numbers, dtype=int)
    target_numbers = np.asarray(target.numbers, dtype=int)
    penalties = nearest_image_distance_matrix(
        reference_positions, target_positions, reference.cell.array
    )
    penalties[reference_numbers[:, None] != target_numbers[None, :]] = 1e9
    row_ids, column_ids = linear_sum_assignment(penalties)
    order = [int(column) for column in column_ids[np.argsort(row_ids)]]
    target.set_scaled_positions(target_positions[order])
    target.set_atomic_numbers(target_numbers[order])
    labels = target.info.get("mufinder_species_labels")
    if isinstance(labels, list) and len(labels) == len(order):
        target.info["mufinder_species_labels"] = [str(labels[index]) for index in order]
    spins = target.info.get("mufinder_atomic_spins")
    if isinstance(spins, list) and len(spins) == len(order):
        target.info["mufinder_atomic_spins"] = [float(spins[index]) for index in order]


def _minimise_displacements(reference: Atoms, target: Atoms) -> None:
    reference_positions = reference.get_scaled_positions(wrap=True)
    target_positions = target.get_scaled_positions(wrap=True)
    # Each target atom moves to the image nearest its reference atom, so the muon's
    # image is the one the generated path was measured to.
    target.set_scaled_positions(
        reference_positions
        + nearest_image_deltas(reference_positions, target_positions, reference.cell.array)
    )


# --- Symmetry-guided TS discovery, profiles, plane clipping, seeding & ridge nudging ---

_CORRIDOR_MIN_S = 0.08
_CORRIDOR_MAX_S = 0.92
_CUBE_VERTICES_FRAC = np.array(
    [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
    dtype=float,
)
_CUBE_EDGES = (
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
)


def _wrap_fractional_clean(position: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    wrapped = wrap_fractional(position, snap_tolerance=1e-12)
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


_FACE_IMAGE_TOL = 1e-9
#: Round-off allowed above a hop-length cutoff, so a rigid drift cannot drop a hop at it.
_CUTOFF_ROUNDOFF_ANG = 1e-9


def _is_explicit_periodic_image(position: np.ndarray) -> bool:
    """Return whether ``position`` specifies an explicit periodic image outside ``[0, 1]^3``.

    Allows ``_FACE_IMAGE_TOL`` outside ``[0, 1]`` on both cell faces so
    floating-point roundoff (for instance ``-2.9e-17`` or ``1.0 + 1e-16`` from
    a Cartesian round-trip) and exact ``1.0`` face coordinates from CASTEP
    ``-out.cell`` files are not mistaken for explicit multi-cell shifts.
    """

    return bool(np.any(position < -_FACE_IMAGE_TOL) or np.any(position > 1.0 + _FACE_IMAGE_TOL))


def _clamp_unit_face_roundoff(position: np.ndarray) -> np.ndarray:
    clamped = np.where((position < 0.0) & (position >= -_FACE_IMAGE_TOL), 0.0, position)
    return np.where((clamped > 1.0) & (clamped <= 1.0 + _FACE_IMAGE_TOL), 1.0, clamped)


def _product_muon_in_frame(raw_muon: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Return the product's own muon moved by ``shift`` into the reactant's frame.

    A position inside the unit cell, faces and their round-off included, stays inside
    it, so moving it cannot make it read as an explicit periodic image; an explicit
    image keeps its image.
    """

    raw = np.asarray(raw_muon, dtype=float).reshape(3)
    moved = raw + np.asarray(shift, dtype=float).reshape(3)
    if _is_explicit_periodic_image(raw):
        return moved
    return _wrap_unit(moved)


def _unwrapped_hop_endpoints(
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    lattice: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact unwrapped ``(f_A, f_B + m)`` pair defining the hop."""

    f_start = np.asarray(start_fractional, dtype=float).reshape(3)
    f_end_raw = np.asarray(end_fractional, dtype=float).reshape(3)
    if not np.all(np.isfinite(f_start)) or not np.all(np.isfinite(f_end_raw)):
        raise EnergyBarrierError("Hop endpoints must contain finite fractional coordinates.")
    if _is_explicit_periodic_image(f_start) or _is_explicit_periodic_image(f_end_raw):
        return f_start, f_end_raw
    f_start = _clamp_unit_face_roundoff(f_start)
    f_end_raw = _clamp_unit_face_roundoff(f_end_raw)
    delta = np.asarray(nearest_image_delta(f_end_raw, f_start, lattice), dtype=float)
    raw_len = float(np.linalg.norm((f_end_raw - f_start) @ lattice))
    min_len = float(np.linalg.norm(delta @ lattice))
    if raw_len <= min_len + 1e-12:
        return f_start, f_end_raw
    shift = np.rint(f_start + delta - f_end_raw)
    return f_start, f_end_raw + shift


def unwrapped_hop_endpoints(
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact unwrapped ``(f_A, f_B + m)`` endpoint pair for a hop."""

    lattice = lattice_matrix(lattice_vectors, error=EnergyBarrierError)
    return _unwrapped_hop_endpoints(start_fractional, end_fractional, lattice)


def _host_positions_fractional(structure: Structure) -> np.ndarray:
    positions = np.asarray(structure.fractional_positions, dtype=float).reshape(-1, 3)
    keep = [index for index, label in enumerate(structure.species) if not is_muon_label(label)]
    if not keep:
        return np.empty((0, 3), dtype=float)
    return positions[keep]


def _host_clearances_ang(
    points_fractional: np.ndarray,
    host_fractional: np.ndarray,
    lattice: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points_fractional, dtype=float).reshape(-1, 3)
    if host_fractional.size == 0:
        return np.full((len(points),), float("inf"), dtype=float)
    distances = nearest_image_distance_matrix(points, host_fractional, lattice)
    return distances.min(axis=1)


def _default_corridor_radius_ang(hop_length_ang: float, lattice: np.ndarray) -> float:
    shortest = shortest_translation_length(lattice, error=EnergyBarrierError)
    return float(min(max(0.55 * hop_length_ang, 0.75), 0.45 * shortest, 2.25))


def _hop_metrics(
    point_cartesian: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(path_length_ang, reaction_coordinate, lateral_offset_ang)``."""

    hop = r_end - r_start
    hop_length = float(np.linalg.norm(hop))
    if hop_length <= 1e-12:
        raise EnergyBarrierError("Hop start and end positions must be distinct.")
    hop_hat = hop / hop_length
    rel = point_cartesian - r_start
    proj = float(np.dot(rel, hop_hat))
    reaction_coordinate = proj / hop_length
    lateral = float(np.linalg.norm(rel - proj * hop_hat))
    path_length = float(
        np.linalg.norm(point_cartesian - r_start) + np.linalg.norm(r_end - point_cartesian)
    )
    return path_length, reaction_coordinate, lateral


def _in_corridor(
    point_cartesian: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
    *,
    corridor_radius_ang: float,
    s_min: float = _CORRIDOR_MIN_S,
    s_max: float = _CORRIDOR_MAX_S,
) -> bool:
    _path_len, reaction_coord, lateral = _hop_metrics(point_cartesian, r_start, r_end)
    return (s_min <= reaction_coord <= s_max) and (lateral <= corridor_radius_ang + 1e-9)


#: How far (Å) a supercell's lattice vectors may sit from whole multiples of the UEP
#: field's: the precision CASTEP prints a cell to, not a structural tolerance.
_UEP_REGISTRATION_TOLERANCE_ANG = 1e-3


def _uep_supercell_matrix(
    uep_lattice: Sequence[Sequence[float]], lattice: Sequence[Sequence[float]]
) -> np.ndarray | None:
    """The integer matrix taking the UEP field's cell to ``lattice``, ``None`` if there is none."""

    base = np.asarray(uep_lattice, dtype=float)
    target = np.asarray(lattice, dtype=float)
    detection = detect_supercell_matrix_from_lattices(base, target)
    if not detection.is_supercell:
        return None
    matrix = np.asarray(detection.matrix, dtype=float)
    if not np.allclose(matrix @ base, target, rtol=0.0, atol=_UEP_REGISTRATION_TOLERANCE_ANG):
        return None
    return matrix


def uep_registered(
    uep_lattice: Sequence[Sequence[float]], lattice: Sequence[Sequence[float]]
) -> bool:
    """Whether ``lattice`` is a supercell of the UEP field's ``uep_lattice``.

    A UEP is read in a hop's cell only then: whole multiples of the field's cell
    vectors give the cell's to CASTEP's printed precision, and its points map into
    the field's cell by that matrix. Any other cell has no registration to the field.
    """

    return _uep_supercell_matrix(uep_lattice, lattice) is not None


def _uep_cartesian_points(
    points_fractional: np.ndarray,
    lattice: np.ndarray,
    uep_field: UepField,
) -> np.ndarray:
    """Map fractional coordinates in ``lattice`` into Cartesian coordinates for ``uep_field``.

    Raises :class:`EnergyBarrierError` when ``lattice`` is not a supercell of the
    field's cell (see :func:`uep_registered`).
    """

    uep_lattice = lattice_matrix(uep_field.lattice_vectors, error=EnergyBarrierError)
    matrix = _uep_supercell_matrix(uep_lattice, lattice)
    if matrix is None:
        raise EnergyBarrierError(
            "The UEP field's cell is not registered to this supercell: "
            "the cell is not a supercell of the field's cell."
        )
    host_frac = np.asarray(points_fractional, dtype=float).reshape(-1, 3) @ matrix
    return fractional_to_cartesian(host_frac, uep_lattice, error=EnergyBarrierError)


_UEP_EVAL_CHUNK_SIZE = 8


def _evaluate_uep_potential(
    points_fractional: np.ndarray,
    lattice: np.ndarray,
    uep_field: UepField,
) -> np.ndarray:
    cart = _uep_cartesian_points(points_fractional, lattice, uep_field)
    if len(cart) == 0:
        return np.empty((0,), dtype=float)
    chunks: list[np.ndarray] = []
    for start in range(0, len(cart), _UEP_EVAL_CHUNK_SIZE):
        total, _electronic, _ionic = uep_field.potential(cart[start : start + _UEP_EVAL_CHUNK_SIZE])
        chunks.append(np.asarray(total, dtype=float).reshape(-1))
    return np.concatenate(chunks)


def _classify_hop_operations(
    operations: SymmetryOperations,
    f_start: np.ndarray,
    f_end: np.ndarray,
    lattice: np.ndarray,
    *,
    tolerance_ang: float,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, np.ndarray]]
]:
    """Split path-symmetry operations into ``(Stab_G(A, B), G_{A<->B})`` for unwrapped ``(f_A, f_B)``.

    Each entry is ``(rotation, translation, lattice_shift)``: the common lattice
    shift that lifts the operation onto this finite segment, so
    ``rotation @ x + translation - lattice_shift`` fixes or swaps the two
    unwrapped endpoints themselves, not merely their periodic images.
    """

    rotations, translations = operations
    stabilising: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    exchanging: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for rotation, translation in zip(rotations, translations, strict=True):
        rot = np.asarray(rotation, dtype=float)
        trans = np.asarray(translation, dtype=float)
        img_a = rot @ f_start + trans
        img_b = rot @ f_end + trans

        delta_aa = np.asarray(nearest_image_delta(img_a, f_start, lattice), dtype=float)
        shift_aa = np.rint(img_a - f_start - delta_aa)
        err_aa = float(np.linalg.norm((img_a - shift_aa - f_start) @ lattice))
        err_bb = float(np.linalg.norm((img_b - shift_aa - f_end) @ lattice))
        if err_aa <= tolerance_ang and err_bb <= tolerance_ang:
            stabilising.append((rot, trans, shift_aa))
            continue

        delta_ab = np.asarray(nearest_image_delta(img_a, f_end, lattice), dtype=float)
        shift_ab = np.rint(img_a - f_end - delta_ab)
        err_ab = float(np.linalg.norm((img_a - shift_ab - f_end) @ lattice))
        err_ba = float(np.linalg.norm((img_b - shift_ab - f_start) @ lattice))
        if err_ab <= tolerance_ang and err_ba <= tolerance_ang:
            exchanging.append((rot, trans, shift_ab))

    return stabilising, exchanging


def _is_identity_operation(rotation: np.ndarray, translation: np.ndarray) -> bool:
    return bool(
        np.allclose(rotation, np.eye(3), atol=1e-9)
        and np.allclose(translation - np.rint(translation), 0.0, atol=1e-8)
    )


def _lifted_hop_operations(
    operations: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], *, exchanges: bool
) -> tuple[HopOperation, ...]:
    """The non-identity entries of ``operations`` as :class:`HopOperation` records."""

    lifted: list[HopOperation] = []
    for rotation, translation, shift in operations:
        if not exchanges and _is_identity_operation(rotation, translation):
            continue
        lifted.append(
            HopOperation(
                rotation=tuple(
                    (float(row[0]), float(row[1]), float(row[2]))
                    for row in np.asarray(rotation, dtype=float)
                ),
                translation=(float(translation[0]), float(translation[1]), float(translation[2])),
                lattice_shift=(int(shift[0]), int(shift[1]), int(shift[2])),
                exchanges_endpoints=exchanges,
            )
        )
    return tuple(lifted)


def _operations_fixing(
    unwrapped_fractional: np.ndarray,
    operations: Sequence[HopOperation],
    lattice: np.ndarray,
    *,
    tolerance_ang: float,
) -> tuple[HopOperation, ...]:
    """The lifted ``operations`` that leave the unwrapped point where it is, unwrapped."""

    point = np.asarray(unwrapped_fractional, dtype=float).reshape(3)
    return tuple(
        operation
        for operation in operations
        if float(np.linalg.norm((operation.image(point) - point) @ lattice)) <= tolerance_ang
    )


def distance_to_hop_segment_ang(
    cartesian_position_ang: Sequence[float],
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Distance in Å from an unwrapped Cartesian point to the finite unwrapped hop segment.

    ``start_fractional`` and ``end_fractional`` are taken as the exact unwrapped
    endpoint pair (as :func:`unwrapped_hop_endpoints` gives it); nothing is wrapped.
    """

    lattice = lattice_matrix(lattice_vectors, error=EnergyBarrierError)
    return _segment_distance_ang(
        np.asarray(cartesian_position_ang, dtype=float).reshape(3),
        np.asarray(start_fractional, dtype=float).reshape(3) @ lattice,
        np.asarray(end_fractional, dtype=float).reshape(3) @ lattice,
    )


def _segment_distance_ang(point: np.ndarray, r_start: np.ndarray, r_end: np.ndarray) -> float:
    """Distance in Å from a Cartesian point to the finite segment ``r_start``–``r_end``."""

    hop = r_end - r_start
    length_sq = float(np.dot(hop, hop))
    t = 0.0 if length_sq <= 0.0 else float(np.clip(np.dot(point - r_start, hop) / length_sq, 0, 1))
    return float(np.linalg.norm(point - (r_start + t * hop)))


def _point_stabiliser_operations(
    point_fractional: Sequence[float] | np.ndarray,
    operations: SymmetryOperations,
    lattice: np.ndarray,
    *,
    tolerance_ang: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rotations, translations = operations
    point = np.asarray(point_fractional, dtype=float).reshape(3)
    images = rotations @ point + translations
    distances = nearest_image_distance_matrix(images, point.reshape(1, 3), lattice)[:, 0]
    indices = np.flatnonzero(distances <= tolerance_ang)
    return [
        (
            np.asarray(rotations[int(index)], dtype=float),
            np.asarray(translations[int(index)], dtype=float),
        )
        for index in indices
    ]


def _locus_interval_1d(
    anchor_cart: np.ndarray,
    direction: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
    *,
    corridor_radius_ang: float,
    s_min: float = _CORRIDOR_MIN_S,
    s_max: float = _CORRIDOR_MAX_S,
) -> tuple[float, float] | None:
    """Return the exact ``[u_min, u_max]`` interval where ``anchor + u * direction`` lies in the corridor."""

    hop = r_end - r_start
    hop_len = float(np.linalg.norm(hop))
    hop_hat = hop / hop_len
    rel0 = anchor_cart - r_start

    # Constraint 1: s_min * hop_len <= (rel0 + u * d) . hop_hat <= s_max * hop_len
    s0 = float(np.dot(rel0, hop_hat))
    sd = float(np.dot(direction, hop_hat))
    low_s, high_s = -float("inf"), float("inf")
    if abs(sd) <= 1e-12:
        if not (s_min * hop_len - 1e-9 <= s0 <= s_max * hop_len + 1e-9):
            return None
    else:
        t1 = (s_min * hop_len - s0) / sd
        t2 = (s_max * hop_len - s0) / sd
        low_s, high_s = min(t1, t2), max(t1, t2)

    # Constraint 2: ||rel0_perp + u * d_perp||^2 <= R^2
    rel0_perp = rel0 - s0 * hop_hat
    d_perp = direction - sd * hop_hat
    a_coeff = float(np.dot(d_perp, d_perp))
    b_coeff = 2.0 * float(np.dot(rel0_perp, d_perp))
    c_coeff = float(np.dot(rel0_perp, rel0_perp)) - corridor_radius_ang**2
    low_r, high_r = -float("inf"), float("inf")
    if a_coeff <= 1e-12:
        if c_coeff > 1e-9:
            return None
    else:
        disc = b_coeff**2 - 4.0 * a_coeff * c_coeff
        if disc < -1e-9:
            return None
        sqrt_disc = float(np.sqrt(max(0.0, disc)))
        low_r = (-b_coeff - sqrt_disc) / (2.0 * a_coeff)
        high_r = (-b_coeff + sqrt_disc) / (2.0 * a_coeff)

    low = max(low_s, low_r)
    high = min(high_s, high_r)
    if not np.isfinite(low) or not np.isfinite(high) or low > high + 1e-9:
        return None
    if low > high:
        mid = 0.5 * (low + high)
        return (mid, mid)
    return (float(low), float(high))


def _optimize_locus_clearance(
    anchor_cart: np.ndarray,
    basis_cartesian: np.ndarray,
    host_fractional: np.ndarray,
    lattice: np.ndarray,
    *,
    r_start: np.ndarray | None = None,
    r_end: np.ndarray | None = None,
    bounds_ang: Sequence[tuple[float, float]] | None = None,
    corridor_radius_ang: float | None = None,
    order_origin_fractional: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Maximise host clearance over free locus coordinates ``u`` inside the allowed region.

    Grid points of equal clearance (to 1e-5 Å) and path length (to 1e-6 Å) are
    taken in the order of their fractional positions less
    ``order_origin_fractional`` (:func:`_order_key`), so a rigid shift of the
    locus and host with that origin picks the same point.
    Returns ``None`` when no point on the locus intersects the requested corridor or region.
    """

    origin = (
        np.zeros(3, dtype=float)
        if order_origin_fractional is None
        else np.asarray(order_origin_fractional, dtype=float)
    )

    dim = int(basis_cartesian.shape[0])
    inv_lattice = np.linalg.inv(lattice)
    has_corridor = r_start is not None and r_end is not None and bounds_ang is None
    if has_corridor:
        assert r_start is not None and r_end is not None
        hop_len = float(np.linalg.norm(r_end - r_start))
        radius = (
            float(corridor_radius_ang)
            if corridor_radius_ang is not None
            else _default_corridor_radius_ang(hop_len, lattice)
        )
    else:
        hop_len = 0.0
        shortest = shortest_translation_length(lattice, error=EnergyBarrierError)
        radius = (
            float(corridor_radius_ang)
            if corridor_radius_ang is not None
            else float(min(0.5 * shortest, 2.0))
        )

    if dim == 0:
        if has_corridor:
            assert r_start is not None and r_end is not None
            if not _in_corridor(anchor_cart, r_start, r_end, corridor_radius_ang=radius):
                return None
        f_pt = anchor_cart @ inv_lattice
        clearance = float(_host_clearances_ang(f_pt.reshape(1, 3), host_fractional, lattice)[0])
        return np.empty((0,), dtype=float), anchor_cart.copy(), clearance

    def _inside_region(coords: np.ndarray) -> bool:
        if bounds_ang is not None:
            return all(
                low - 1e-9 <= float(value) <= high + 1e-9
                for value, (low, high) in zip(coords, bounds_ang, strict=True)
            )
        if has_corridor:
            assert r_start is not None and r_end is not None
            return _in_corridor(
                anchor_cart + coords @ basis_cartesian,
                r_start,
                r_end,
                corridor_radius_ang=radius,
            )
        return float(np.linalg.norm(coords)) <= radius + 1e-9

    def _eval_batch(coord_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cart_points = anchor_cart[None, :] + coord_grid @ basis_cartesian
        frac_points = cart_points @ inv_lattice
        clearances = _host_clearances_ang(frac_points, host_fractional, lattice)
        return cart_points, clearances

    if dim == 1:
        if bounds_ang is not None:
            low, high = float(bounds_ang[0][0]), float(bounds_ang[0][1])
        elif has_corridor:
            assert r_start is not None and r_end is not None
            interval = _locus_interval_1d(
                anchor_cart, basis_cartesian[0], r_start, r_end, corridor_radius_ang=radius
            )
            if interval is None:
                return None
            low, high = interval
        else:
            low, high = -radius, radius

        grid_u = np.linspace(low, high, 41)
        cart_grid, clearances = _eval_batch(grid_u[:, None])
        if has_corridor and r_start is not None and r_end is not None:
            path_lens = np.linalg.norm(cart_grid - r_start[None, :], axis=1) + np.linalg.norm(
                r_end[None, :] - cart_grid, axis=1
            )
        else:
            path_lens = np.abs(grid_u)
        order = sorted(
            range(len(grid_u)),
            key=lambda i: (
                -round(float(clearances[i]), 5),
                round(float(path_lens[i]), 6),
                _order_key(cart_grid[i] @ inv_lattice - origin),
            ),
        )
        best_idx = order[0]
        best_u = float(grid_u[best_idx])
        best_clearance = float(clearances[best_idx])

        if high - low > 1e-7:
            step = (high - low) / 40.0
            sub_low = max(low, best_u - step)
            sub_high = min(high, best_u + step)

            def neg_clearance(val: float) -> float:
                pt = anchor_cart + float(val) * basis_cartesian[0]
                return -float(
                    _host_clearances_ang(
                        (pt @ inv_lattice).reshape(1, 3), host_fractional, lattice
                    )[0]
                )

            opt = minimize_scalar(
                neg_clearance,
                bounds=(sub_low, sub_high),
                method="bounded",
                options={"xatol": 1e-6},
            )
            cand_u = float(opt.x)
            cand_clearance = -float(opt.fun)
            if cand_clearance > best_clearance + 1e-7:
                best_u = cand_u
                best_clearance = cand_clearance
        u_vec = np.array([best_u], dtype=float)
        return u_vec, anchor_cart + u_vec @ basis_cartesian, best_clearance

    # dim == 2 or dim == 3
    if bounds_ang is not None:
        axes = [
            np.linspace(float(low), float(high), 21 if dim == 2 else 9) for low, high in bounds_ang
        ]
    elif has_corridor and r_start is not None and r_end is not None:
        r_mid = 0.5 * (r_start + r_end)
        u_center = (r_mid - anchor_cart) @ basis_cartesian.T
        span = float(np.hypot(0.5 * hop_len, radius))
        axes = [
            np.linspace(
                float(u_center[axis]) - span, float(u_center[axis]) + span, 21 if dim == 2 else 9
            )
            for axis in range(dim)
        ]
    else:
        axes = [np.linspace(-radius, radius, 21 if dim == 2 else 9) for _ in range(dim)]

    mesh = np.meshgrid(*axes, indexing="ij")
    coord_candidates = np.stack([grid.ravel() for grid in mesh], axis=-1)
    if has_corridor and r_start is not None and r_end is not None:
        cart_all = anchor_cart[None, :] + coord_candidates @ basis_cartesian
        hop_vec = r_end - r_start
        hop_hat = hop_vec / hop_len
        rel = cart_all - r_start[None, :]
        proj = rel @ hop_hat
        s_vals = proj / hop_len
        perp = rel - proj[:, None] * hop_hat[None, :]
        rho_vals = np.linalg.norm(perp, axis=1)
        valid_mask = (
            (s_vals >= _CORRIDOR_MIN_S) & (s_vals <= _CORRIDOR_MAX_S) & (rho_vals <= radius + 1e-9)
        )
        coord_candidates = coord_candidates[valid_mask]
    elif bounds_ang is None:
        valid_mask = np.linalg.norm(coord_candidates, axis=1) <= radius + 1e-9
        coord_candidates = coord_candidates[valid_mask]

    if len(coord_candidates) == 0:
        return None

    cart_grid, clearances = _eval_batch(coord_candidates)
    if has_corridor and r_start is not None and r_end is not None:
        path_lens = np.linalg.norm(cart_grid - r_start[None, :], axis=1) + np.linalg.norm(
            r_end[None, :] - cart_grid, axis=1
        )
    else:
        path_lens = np.linalg.norm(coord_candidates, axis=1)
    best_idx = min(
        range(len(coord_candidates)),
        key=lambda i: (
            -round(float(clearances[i]), 5),
            round(float(path_lens[i]), 6),
            _order_key(cart_grid[i] @ inv_lattice - origin),
        ),
    )
    best_u = coord_candidates[best_idx].copy()
    best_clearance = float(clearances[best_idx])

    def objective(coords: np.ndarray) -> float:
        vec = np.asarray(coords, dtype=float)
        if not _inside_region(vec):
            return 1e6 + float(np.linalg.norm(vec - best_u))
        pt = anchor_cart + vec @ basis_cartesian
        clr = float(
            _host_clearances_ang((pt @ inv_lattice).reshape(1, 3), host_fractional, lattice)[0]
        )
        return -clr

    result = minimize(
        objective,
        best_u,
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 200},
    )
    cand_u = np.asarray(result.x, dtype=float)
    if _inside_region(cand_u):
        cand_cart = anchor_cart + cand_u @ basis_cartesian
        cand_clearance = float(
            _host_clearances_ang((cand_cart @ inv_lattice).reshape(1, 3), host_fractional, lattice)[
                0
            ]
        )
        if cand_clearance > best_clearance + 1e-7:
            best_u = cand_u
            best_clearance = cand_clearance
    return best_u, anchor_cart + best_u @ basis_cartesian, best_clearance


def _voronoi_aperture_points(
    host_fractional: np.ndarray,
    lattice: np.ndarray,
    f_start: np.ndarray,
    f_end: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
    *,
    corridor_radius_ang: float,
    occupancy_tolerance_ang: float,
) -> list[np.ndarray]:
    """Return unwrapped Cartesian Voronoi/Delaunay shared-face, shared-edge, and cavity points."""

    if host_fractional.size == 0:
        return []
    r_mid = 0.5 * (r_start + r_end)
    hop_len = float(np.linalg.norm(r_end - r_start))
    shortest = shortest_translation_length(lattice, error=EnergyBarrierError)
    shell_radius = 0.5 * hop_len + corridor_radius_ang + max(3.5, shortest)
    heights = lattice_plane_heights(lattice, error=EnergyBarrierError)
    margin_frac = shell_radius / heights

    f_min = np.minimum(f_start, f_end) - margin_frac
    f_max = np.maximum(f_start, f_end) + margin_frac
    center_cell = np.rint(0.5 * (f_start + f_end)).astype(int)
    ranges = [
        range(
            min(int(np.floor(f_min[axis])), int(center_cell[axis]) - 1),
            max(int(np.ceil(f_max[axis])), int(center_cell[axis]) + 1) + 1,
        )
        for axis in range(3)
    ]

    shifts = np.array(
        [(ix, iy, iz) for ix in ranges[0] for iy in ranges[1] for iz in ranges[2]],
        dtype=float,
    )
    replicated_frac = (host_fractional[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    replicated_cart = replicated_frac @ lattice
    keep_mask = np.linalg.norm(replicated_cart - r_mid[None, :], axis=1) <= shell_radius + 1e-6
    points_cart = replicated_cart[keep_mask]
    if len(points_cart) < 4:
        return []

    try:
        triangulation = Delaunay(points_cart)
    except Exception:  # noqa: BLE001 - degenerate/coplanar host configurations skip Voronoi
        return []

    inv_lattice = np.linalg.inv(lattice)
    raw_points: list[np.ndarray] = []
    seen_faces: set[tuple[int, int, int]] = set()
    seen_edges: set[tuple[int, int]] = set()

    for simplex_idx, simplex in enumerate(triangulation.simplices):
        verts = points_cart[simplex]
        # 1. Tetrahedron circumcenter (Voronoi vertex / interstitial cavity)
        mat = 2.0 * (verts[1:] - verts[0])
        if abs(float(np.linalg.det(mat))) > 1e-8:
            rhs = np.sum(verts[1:] ** 2, axis=1) - float(np.dot(verts[0], verts[0]))
            try:
                circumcenter = np.linalg.solve(mat, rhs)
            except np.linalg.LinAlgError:
                circumcenter = None
            if circumcenter is not None and _in_corridor(
                circumcenter, r_start, r_end, corridor_radius_ang=corridor_radius_ang
            ):
                raw_points.append(circumcenter)

        # 2. Shared triangular faces (aperture circumcenters)
        neighbors = triangulation.neighbors[simplex_idx]
        for local_opp in range(4):
            if int(neighbors[local_opp]) < 0:
                continue
            face = tuple(sorted(int(simplex[i]) for i in range(4) if i != local_opp))
            if face in seen_faces:
                continue
            seen_faces.add(face)
            pa, pb, pc = points_cart[face[0]], points_cart[face[1]], points_cart[face[2]]
            u_vec = pb - pa
            v_vec = pc - pa
            gram = np.array(
                [
                    [float(np.dot(u_vec, u_vec)), float(np.dot(u_vec, v_vec))],
                    [float(np.dot(u_vec, v_vec)), float(np.dot(v_vec, v_vec))],
                ],
                dtype=float,
            )
            if abs(float(np.linalg.det(gram))) <= 1e-8:
                continue
            alpha, beta = np.linalg.solve(gram, 0.5 * np.array([gram[0, 0], gram[1, 1]]))
            if alpha >= -1e-6 and beta >= -1e-6 and alpha + beta <= 1.0 + 1e-6:
                c_tri = pa + alpha * u_vec + beta * v_vec
                if _in_corridor(c_tri, r_start, r_end, corridor_radius_ang=corridor_radius_ang):
                    raw_points.append(c_tri)

        # 3. Shared edges (bridge / square-window diagonal midpoints)
        for left_i, right_i in combinations(range(4), 2):
            a_idx, b_idx = int(simplex[left_i]), int(simplex[right_i])
            edge = (a_idx, b_idx) if a_idx < b_idx else (b_idx, a_idx)
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            midpoint = 0.5 * (points_cart[edge[0]] + points_cart[edge[1]])
            if not _in_corridor(midpoint, r_start, r_end, corridor_radius_ang=corridor_radius_ang):
                continue
            half_edge = 0.5 * float(np.linalg.norm(points_cart[edge[1]] - points_cart[edge[0]]))
            clearance = float(
                _host_clearances_ang(
                    (midpoint @ inv_lattice).reshape(1, 3), host_fractional, lattice
                )[0]
            )
            if clearance > occupancy_tolerance_ang and clearance >= 0.95 * half_edge - 1e-4:
                raw_points.append(midpoint)

    if not raw_points:
        return []
    # Filter occupied points before returning
    cand_arr = np.asarray(raw_points, dtype=float)
    clearances = _host_clearances_ang(cand_arr @ inv_lattice, host_fractional, lattice)
    return [cand_arr[index] for index in np.flatnonzero(clearances > occupancy_tolerance_ang)]


def _corridor_special_wyckoff_points(
    pristine_structure: Structure,
    supercell_matrix: np.ndarray,
    lattice: np.ndarray,
    f_start: np.ndarray,
    f_end: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
    *,
    corridor_radius_ang: float,
    occupancy_tolerance_ang: float,
    symprec: float,
) -> list[np.ndarray]:
    """Return unwrapped Cartesian coordinates of unoccupied special host Wyckoff sites in the corridor."""

    host_cell = spglib_cell(pristine_structure)
    if host_cell is None:
        return []
    host_lattice, host_positions, _host_numbers = host_cell
    host_ops = symmetry_operations(host_cell, symprec=float(symprec))
    if host_ops is None:
        return []
    host_rots, host_trans = host_ops
    inv_supercell_matrix = np.linalg.inv(supercell_matrix)
    r_mid = 0.5 * (r_start + r_end)

    seed_host_points: list[tuple[float, float, float]] = []
    for alpha in (0.25, 0.5, 0.75):
        f_sample_super = (1.0 - alpha) * f_start + alpha * f_end
        f_sample_host = _wrap_fractional_clean(f_sample_super @ supercell_matrix)
        seed_host_points.append(f_sample_host)

    search_tol = max(corridor_radius_ang, 0.5)
    non_identity_ops = [
        (np.asarray(rot, dtype=float), np.asarray(trans, dtype=float))
        for rot, trans in zip(host_rots, host_trans, strict=True)
        if not (
            np.allclose(rot, np.eye(3), atol=1e-9)
            and np.allclose(np.asarray(trans, dtype=float) - np.rint(trans), 0.0, atol=1e-9)
        )
    ]

    special_host_positions: list[tuple[float, float, float]] = []
    for seed in seed_host_points:
        nearby_dim12_ops: list[tuple[float, tuple[np.ndarray, np.ndarray]]] = []
        seen_subspace_keys: list[tuple[int, np.ndarray]] = []
        seen_subspace_positions: list[np.ndarray] = []
        for op in non_identity_ops:
            locus = project_to_symmetry_locus(seed, [op], host_lattice)
            if locus is None or locus.dimension >= 3 or locus.distance_ang > search_tol + 1e-9:
                continue
            special_host_positions.append(locus.fractional_position)
            if locus.dimension in (1, 2):
                pos_arr = np.asarray(locus.fractional_position, dtype=float)
                proj_mat = locus.constraint_normals_cartesian.T @ locus.constraint_normals_cartesian
                near_seen = (
                    nearest_image_within(pos_arr, seen_subspace_positions, host_lattice, 1e-4)[0]
                    if seen_subspace_positions
                    else ()
                )
                duplicate_subspace = any(
                    dim_prev == locus.dimension
                    and bool(near)
                    and np.allclose(proj_mat, proj_prev, atol=1e-4)
                    for (dim_prev, proj_prev), near in zip(
                        seen_subspace_keys, near_seen, strict=True
                    )
                )
                if not duplicate_subspace:
                    seen_subspace_keys.append((locus.dimension, proj_mat))
                    seen_subspace_positions.append(pos_arr)
                    nearby_dim12_ops.append((locus.distance_ang, op))

        nearby_dim12_ops.sort(key=lambda item: item[0])
        for (_, op_a), (_, op_b) in combinations(nearby_dim12_ops[:24], 2):
            joint = project_to_symmetry_locus(seed, [op_a, op_b], host_lattice)
            if joint is None or joint.dimension >= 3 or joint.distance_ang > search_tol + 1e-9:
                continue
            special_host_positions.append(joint.fractional_position)

    if not special_host_positions:
        return []

    # Expand to distinct orbits in the host unit cell and filter occupied sites.
    host_unique: list[np.ndarray] = []
    for pos in special_host_positions:
        arr = np.asarray(pos, dtype=float)
        if host_unique and bool(np.any(nearest_image_within(arr, host_unique, host_lattice, 1e-4))):
            continue
        orbit = symmetry_orbit(
            arr, host_ops, lattice_vectors=host_lattice, tolerance=max(float(symprec), 1e-5)
        )
        if not orbit:
            continue
        if len(orbit) >= len(host_rots):
            # Verify stabilizer > 1 (special position)
            imgs = np.mod(host_rots @ arr + host_trans, 1.0)
            stab = int(
                np.count_nonzero(
                    nearest_image_distance_matrix(imgs, arr.reshape(1, 3), host_lattice)[:, 0]
                    <= max(float(symprec) * 10.0, 1e-4)
                )
            )
            if stab <= 1:
                continue
        if host_positions.size:
            host_dist = nearest_image_distance_matrix(orbit, host_positions, host_lattice)
            if bool(np.any(host_dist <= occupancy_tolerance_ang)):
                continue
        # Keep each member not within 1e-4 A of a kept site or of an earlier kept member.
        members = np.asarray(orbit, dtype=float).reshape(-1, 3)
        near_kept = np.any(nearest_image_within(members, host_unique, host_lattice, 1e-4), axis=1)
        near_member = nearest_image_within(members, members, host_lattice, 1e-4)
        kept_members: list[int] = []
        for index, member_arr in enumerate(members):
            if not near_kept[index] and not bool(np.any(near_member[index, kept_members])):
                kept_members.append(index)
                host_unique.append(member_arr)

    if not host_unique:
        return []

    # Tile special host sites across integer host-cell translations covering the corridor.
    f_host_start = f_start @ supercell_matrix
    f_host_end = f_end @ supercell_matrix
    host_heights = lattice_plane_heights(host_lattice, error=EnergyBarrierError)
    host_margin = (corridor_radius_ang + 0.5) / host_heights
    h_min = np.floor(np.minimum(f_host_start, f_host_end) - host_margin).astype(int)
    h_max = np.ceil(np.maximum(f_host_start, f_host_end) + host_margin).astype(int)

    corridor_points: list[np.ndarray] = []
    for base in host_unique:
        for ix in range(int(h_min[0]), int(h_max[0]) + 1):
            for iy in range(int(h_min[1]), int(h_max[1]) + 1):
                for iz in range(int(h_min[2]), int(h_max[2]) + 1):
                    f_super = (base + np.array([ix, iy, iz], dtype=float)) @ inv_supercell_matrix
                    r_cart = f_super @ lattice
                    if _in_corridor(
                        r_cart, r_start, r_end, corridor_radius_ang=corridor_radius_ang
                    ):
                        # Keep nearest image close to r_mid
                        if (
                            float(np.linalg.norm(r_cart - r_mid))
                            <= 0.5 * float(np.linalg.norm(r_end - r_start))
                            + corridor_radius_ang
                            + 1e-6
                        ):
                            corridor_points.append(r_cart)
    return corridor_points


def _make_ts_candidate(
    unwrapped_cartesian: np.ndarray,
    locus: SymmetryLocus,
    *,
    f_start: np.ndarray,
    f_end: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
    lattice: np.ndarray,
    host_fractional: np.ndarray,
    path_operations: SymmetryOperations,
    exchanging_ops: Sequence[HopOperation],
    fixing_ops: Sequence[HopOperation],
    source: str,
    symprec: float,
    uep_field: UepField | None,
    idpp_linear_fallback: bool = False,
) -> TransitionStateCandidate:
    inv_lattice = np.linalg.inv(lattice)
    f_unwrapped = unwrapped_cartesian @ inv_lattice
    f_wrapped = _wrap_fractional_clean(f_unwrapped)
    clearance = float(_host_clearances_ang(f_unwrapped.reshape(1, 3), host_fractional, lattice)[0])
    path_length, reaction_coord, lateral = _hop_metrics(unwrapped_cartesian, r_start, r_end)

    stab_tol = max(float(symprec) * 10.0, 1e-3)
    stab_ops = _point_stabiliser_operations(
        f_wrapped, path_operations, lattice, tolerance_ang=stab_tol
    )
    stabilizer_order = max(1, len(stab_ops))
    # The lifted test: the same affine map that swaps or fixes the unwrapped endpoints
    # must fix the unwrapped candidate, so a point on another periodic branch of the
    # operation's fixed set is not credited with it.
    exchange_operations = _operations_fixing(
        f_unwrapped, exchanging_ops, lattice, tolerance_ang=stab_tol
    )
    endpoint_fixing_operations = _operations_fixing(
        f_unwrapped, fixing_ops, lattice, tolerance_ang=stab_tol
    )
    uep_value = (
        None
        if uep_field is None
        else float(_evaluate_uep_potential(f_unwrapped.reshape(1, 3), lattice, uep_field)[0])
    )
    return TransitionStateCandidate(
        start_fractional=(float(f_start[0]), float(f_start[1]), float(f_start[2])),
        end_fractional=(float(f_end[0]), float(f_end[1]), float(f_end[2])),
        fractional_position=f_wrapped,
        unwrapped_fractional_position=(
            float(f_unwrapped[0]),
            float(f_unwrapped[1]),
            float(f_unwrapped[2]),
        ),
        cartesian_position_ang=(
            float(unwrapped_cartesian[0]),
            float(unwrapped_cartesian[1]),
            float(unwrapped_cartesian[2]),
        ),
        locus=locus,
        locus_dimension=int(locus.dimension),
        symmetry_constraint_count=3 - int(locus.dimension),
        stabilizer_order=stabilizer_order,
        exchanges_endpoints=bool(exchange_operations),
        wyckoff_label="",
        site_symmetry_symbol=None,
        clearance_ang=clearance,
        path_length_ang=path_length,
        reaction_coordinate=reaction_coord,
        lateral_offset_ang=lateral,
        source=source,
        uep_potential_ev=uep_value,
        generating_methods=(source,),
        exchange_operations=exchange_operations,
        endpoint_fixing_operations=endpoint_fixing_operations,
        hop_distance_ang=_segment_distance_ang(unwrapped_cartesian, r_start, r_end),
        idpp_linear_fallback=bool(idpp_linear_fallback),
    )


def transition_state_candidate_rank_key(
    candidate: TransitionStateCandidate,
) -> tuple[bool, bool, int, float, tuple[float, ...]]:
    """The candidates' order, a search preference: the chooser lists them by this key.

    Clear of the host first (at least :data:`TS_CANDIDATE_CLEARANCE_FLOOR_ANG` from
    every host atom); within each, a position on an endpoint last; then the verdict
    in search order, with ``Not a direct saddle`` after every other; then the
    distance to the finite unwrapped hop segment (to 1e-4 Å), then the fractional
    position with the hop cell's rigid host drift taken out (to 1e-6, wrapped), so
    neither floating-point noise nor the drift decides between equal-looking
    candidates.
    """

    return (
        candidate.below_clearance_floor,
        candidate.on_endpoint,
        _VERDICT_RANK[candidate.verdict],
        round(float(candidate.hop_distance_ang or 0.0), 4),
        _drift_free_order_key(candidate),
    )


def _drift_free_order_key(candidate: TransitionStateCandidate) -> tuple[float, float, float]:
    """``candidate``'s position in the pristine frame, as :func:`_order_key` orders it."""

    drift = (
        candidate.site_judge.frame_drift
        if candidate.site_judge is not None
        else np.zeros(3, dtype=float)
    )
    return _order_key(np.asarray(candidate.fractional_position, dtype=float) - drift)


@dataclass(frozen=True, slots=True)
class PositionSymmetry:
    """The site symmetry of one position on a hop: its verdict and Wyckoff label."""

    site: SiteJudgement
    wyckoff_label: str
    site_symmetry_symbol: str | None
    #: False while the Wyckoff label is still to be looked up (see
    #: :meth:`CandidateSiteJudge.judge` with ``label=False``); the label fields are then
    #: placeholders.
    labelled: bool = True

    @property
    def determined(self) -> bool:
        """Whether the operations fixing the position were established."""

        return self.site.verdict is not SiteVerdict.SYMMETRY_UNDETERMINED

    @property
    def stabilizer_order(self) -> int | None:
        """How many operations fix the position, or ``None`` when that is unknown."""

        return int(self.site.operation_count) if self.determined else None

    @property
    def exchanges_endpoints(self) -> bool | None:
        """Whether an operation fixing the position swaps the sites, or ``None`` if unknown."""

        return bool(self.site.swaps_endpoints) if self.determined else None


@dataclass(eq=False)
class CandidateSiteJudge:
    """Judges positions of one hop by the site symmetry of the pristine host.

    It holds the operations discovery uses, the supercell lattice and the unwrapped
    endpoints, so the chooser can judge a position the user moves a candidate to.
    With ``determined`` False the host's symmetry was not detected and every
    position is ``Symmetry undetermined``.
    """

    rotations: np.ndarray
    translations: np.ndarray
    lattice: np.ndarray
    start_fractional: np.ndarray
    end_fractional: np.ndarray
    determined: bool
    tolerance_ang: float
    coincidence_tolerance_ang: float
    pristine_structure: Structure
    supercell_matrix: np.ndarray
    symprec: float
    occupancy_tolerance_ang: float
    _wyckoff_cache: dict[tuple, tuple[str, str | None]] = field(default_factory=dict)
    #: The rigid host drift of the frame the positions are in (the hop's reactant
    #: cell's), taken out to name a position's Wyckoff label in the pristine host.
    frame_drift: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def judge(
        self, unwrapped_fractional: Sequence[float] | np.ndarray, *, label: bool = True
    ) -> PositionSymmetry:
        """The verdict and Wyckoff label at an unwrapped supercell fractional position.

        With ``label`` False the Wyckoff lookup (a host-symmetry search, a few
        milliseconds) is left out and the result is marked ``labelled=False``, so a caller
        judging many positions in a row can look the label up once they settle.
        """

        point = np.asarray(unwrapped_fractional, dtype=float).reshape(3)
        if self.determined:
            action = site_pair_action(
                point,
                self.start_fractional,
                self.end_fractional,
                self.rotations,
                self.translations,
                self.lattice,
                tolerance_ang=self.tolerance_ang,
            )
        else:
            action = None
        if action is None:
            site = SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED)
        else:
            site = judge_site(
                action,
                point @ self.lattice,
                self.start_fractional @ self.lattice,
                self.end_fractional @ self.lattice,
                tolerance_ang=self.tolerance_ang,
                coincidence_tolerance_ang=self.coincidence_tolerance_ang,
            )
        if action is None or not action.determined:
            # No established site symmetry, so no Wyckoff position to name.
            return PositionSymmetry(site=site, wyckoff_label="", site_symmetry_symbol=None)
        if not label:
            return PositionSymmetry(
                site=site, wyckoff_label="", site_symmetry_symbol=None, labelled=False
            )
        # The label is the host's, so it is remembered by the host position labelled: the
        # supercell's (spin-filtered) operations can be fewer than the host's.
        f_host = _wrap_fractional_clean(
            _wrap_fractional_clean(point - self.frame_drift) @ self.supercell_matrix
        )
        key = tuple(int(value) for value in np.rint(np.asarray(f_host, dtype=float) * 1e6))
        cached = self._wyckoff_cache.get(key)
        if cached is None:
            match = wyckoff_label_for_position(
                self.pristine_structure,
                f_host,
                symprec=self.symprec,
                occupancy_tolerance_ang=self.occupancy_tolerance_ang,
            )
            cached = (
                match.label if match.matched else "",
                match.site_symmetry_symbol if match.matched else None,
            )
            self._wyckoff_cache[key] = cached
        return PositionSymmetry(site=site, wyckoff_label=cached[0], site_symmetry_symbol=cached[1])


def _method_rank(method: str) -> int:
    try:
        return CANDIDATE_METHODS.index(method)
    except ValueError:
        return len(CANDIDATE_METHODS)


def _same_hop_position(
    kept: TransitionStateCandidate, duplicate: TransitionStateCandidate, tolerance_ang: float
) -> bool:
    """Whether two candidates sit at the same unwrapped position, not merely the same image."""

    offset = np.asarray(kept.cartesian_position_ang, dtype=float) - np.asarray(
        duplicate.cartesian_position_ang, dtype=float
    )
    return float(np.linalg.norm(offset)) <= tolerance_ang


def _merge_duplicate(
    kept: TransitionStateCandidate,
    duplicate: TransitionStateCandidate,
) -> TransitionStateCandidate:
    """``kept`` with ``duplicate``'s generating methods added.

    Operations are not merged: every hop operation was already tested at ``kept``'s
    own position, and one that fixes the duplicate need not fix ``kept``.
    """

    methods = tuple(
        sorted({*kept.generating_methods, *duplicate.generating_methods}, key=_method_rank)
    )
    return replace(
        kept,
        source=methods[0],
        generating_methods=methods,
        idpp_linear_fallback=kept.idpp_linear_fallback or duplicate.idpp_linear_fallback,
    )


def enumerate_transition_state_candidates(
    *,
    pristine_structure: Structure,
    reactant_structure: Structure,
    product_structure: Structure,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    dedup_tolerance_ang: float = 1e-3,
    occupancy_tolerance_ang: float = 0.05,
    corridor_radius_ang: float | None = None,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
    uep_field: UepField | None = None,
) -> tuple[TransitionStateCandidate, ...]:
    """The candidates of :func:`discover_transition_state_candidates`, without its hop line.

    Raises :class:`EnergyBarrierError` when the host's symmetry cannot be detected: a
    bare tuple cannot say that its candidates are geometric seeds for that reason.
    """

    discovery = discover_transition_state_candidates(
        pristine_structure=pristine_structure,
        reactant_structure=reactant_structure,
        product_structure=product_structure,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
        symprec=symprec,
        tol=tol,
        dedup_tolerance_ang=dedup_tolerance_ang,
        occupancy_tolerance_ang=occupancy_tolerance_ang,
        corridor_radius_ang=corridor_radius_ang,
        charge_state=charge_state,
        uep_field=uep_field,
        require_symmetry=True,
    )
    return discovery.candidates


def discover_transition_state_candidates(
    *,
    pristine_structure: Structure,
    reactant_structure: Structure,
    product_structure: Structure,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    tol: float = 1e-4,
    dedup_tolerance_ang: float = 1e-3,
    occupancy_tolerance_ang: float = 0.05,
    corridor_radius_ang: float | None = None,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
    uep_field: UepField | None = None,
    require_symmetry: bool = False,
) -> TransitionStateDiscovery:
    """Enumerate and rank transition-state candidates for one muon hop.

    Preserves the exact unwrapped periodic endpoint pair ``(f_A, f_B + m)``,
    identifies hop-exchanging operations ``G_{A<->B}`` and hop-stabilising
    operations ``Stab_G(A, B)`` among the operations of :func:`hop_symmetry_operations` for a
    muon in ``charge_state``, each
    with the common lattice shift that lifts it onto the segment, projects onto
    0D/1D/2D invariant loci via :func:`project_to_symmetry_locus`, optimises
    free locus coordinates for maximum host clearance inside the hop corridor,
    adds unoccupied corridor special Wyckoff positions, Voronoi / Delaunay
    shared-face/edge apertures, and the IDPP central point.

    Duplicates within ``dedup_tolerance_ang`` merge, keeping the highest-symmetry
    locus and the union of their generating methods. Each surviving candidate is
    judged by its site symmetry and what that does to the endpoint pair
    (:class:`CandidateSiteJudge`) and ordered by
    :func:`transition_state_candidate_rank_key`. When the host's symmetry cannot be
    detected every candidate is ``Symmetry undetermined``, unless ``require_symmetry`` is
    set, when :class:`EnergyBarrierError` is raised before any candidate is generated.

    The endpoints and every candidate are in the reactant cell's frame, the pristine
    host moved by the reactant's rigid host drift (:func:`cell_host_drift`), as
    :func:`enumerate_distinct_muon_paths` gives a hop: the operations are the pristine
    host's as they act in that frame, the product is moved into it, and the special
    Wyckoff positions are the pristine host's moved by the drift.
    """

    reactant_atoms = _structure_to_atoms(reactant_structure, require_muon=True)
    product_atoms = _structure_to_atoms(product_structure, require_muon=True)
    _validate_same_cell_and_composition(reactant_atoms, product_atoms)
    pristine_supercell = _pristine_supercell(pristine_structure, reactant_atoms)
    supercell_matrix = _supercell_matrix_like(
        _structure_to_atoms(pristine_structure, require_muon=False), reactant_atoms
    ).astype(float)
    lattice = np.asarray(reactant_atoms.cell.array, dtype=float)
    inv_lattice = np.linalg.inv(lattice)
    frame_drift = cell_host_drift(pristine_structure, reactant_structure)
    product_shift = frame_drift - cell_host_drift(pristine_structure, product_structure)

    raw_start = (
        _raw_fractional_positions(reactant_atoms)[_muon_index(reactant_atoms)]
        if start_fractional is None
        else start_fractional
    )
    own_product_muon = _raw_fractional_positions(product_atoms)[_muon_index(product_atoms)]
    raw_end = (
        _product_muon_in_frame(own_product_muon, product_shift)
        if end_fractional is None
        else end_fractional
    )
    if end_fractional is None and _is_explicit_periodic_image(own_product_muon):
        # The product's own explicit image stays that image in the reactant's frame,
        # even where the move brings it back inside the cell.
        f_start = np.asarray(raw_start, dtype=float).reshape(3)
        f_end = np.asarray(raw_end, dtype=float).reshape(3)
    else:
        f_start, f_end = _unwrapped_hop_endpoints(raw_start, raw_end, lattice)
    r_start = f_start @ lattice
    r_end = f_end @ lattice
    hop_len = float(np.linalg.norm(r_end - r_start))
    if hop_len <= 1e-6:
        raise EnergyBarrierError("Transition-state endpoints must have distinct muon positions.")
    f_mid = 0.5 * (f_start + f_end)

    corridor_radius = (
        float(corridor_radius_ang)
        if corridor_radius_ang is not None
        else _default_corridor_radius_ang(hop_len, lattice)
    )

    symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
    path_ops = (
        _operations_in_frame(symmetry.operations, frame_drift) if symmetry is not None else None
    )
    symmetry_determined = path_ops is not None
    if path_ops is None and require_symmetry:
        # Fail before any seed is generated: the caller wants symmetry or nothing.
        raise EnergyBarrierError(
            "Could not determine host symmetry for transition-state candidate discovery."
        )
    if path_ops is None:
        # Detection failed: carry on with the identity alone, so the hop still gets its
        # geometric seeds and the chooser says the symmetry is unknown.
        path_ops = (np.eye(3, dtype=int).reshape(1, 3, 3), np.zeros((1, 3), dtype=float))

    # Align reactant and product endpoints when they are not already at (f_start, f_end),
    # and always establish species-preserving minimum-image host correspondence (with the
    # muon matched explicitly) even when the endpoints already sit on their anchors.
    r_muon_now = _single_muon_position(reactant_atoms)
    p_muon_now = _single_muon_position(product_atoms) + product_shift
    endpoints_aligned = nearest_image_distance(r_muon_now, f_start, lattice) <= max(
        float(symprec) * 10.0, 1e-3
    ) and nearest_image_distance(p_muon_now, f_end, lattice) <= max(float(symprec) * 10.0, 1e-3)
    if not endpoints_aligned and not symmetry_determined:
        # Mapping the relaxed endpoints onto this hop needs the host's symmetry.
        raise EnergyBarrierError(
            "The host's symmetry, needed to map the relaxed endpoints onto this hop, "
            "could not be determined."
        )
    if endpoints_aligned:
        aligned_r_atoms = reactant_atoms.copy()
        # The product in the reactant's frame: moved by the difference of their drifts.
        product_in_frame = product_atoms.copy()
        product_in_frame.set_scaled_positions(
            product_atoms.get_scaled_positions(wrap=False) + product_shift
        )
        aligned_p_atoms = _align_atom_order_like(aligned_r_atoms, product_in_frame)
    else:
        product_for_prepare = product_structure
        if list(reactant_atoms.numbers) != list(product_atoms.numbers) or _muon_index(
            reactant_atoms
        ) != _muon_index(product_atoms):
            product_for_prepare = _atoms_to_structure(
                _align_atom_order_like(reactant_atoms, product_atoms),
                template=product_structure,
                origin=product_structure.origin,
                wrap=False,
            )
        prepared = prepare_transition_state_structures(
            pristine_structure=pristine_structure,
            reactant_structure=reactant_structure,
            product_structure=product_for_prepare,
            reactant_anchor_fractional=_wrap_fractional_clean(f_start),
            product_anchor_fractional=_wrap_fractional_clean(f_end),
            symprec=symprec,
            tol=tol,
            charge_state=charge_state,
        )
        aligned_r_atoms = _structure_to_atoms(prepared.reactant, require_muon=True)
        aligned_p_atoms = _align_atom_order_like(
            aligned_r_atoms, _structure_to_atoms(prepared.product, require_muon=True)
        )

    r_unwrapped_frac, p_unwrapped_frac, mid_muon_idx = _unwrapped_endpoint_pair(
        aligned_r_atoms,
        aligned_p_atoms,
        start_fractional=f_start,
        end_fractional=f_end,
        already_unwrapped=True,
    )
    mid_all_frac = np.mod(0.5 * (r_unwrapped_frac + p_unwrapped_frac), 1.0)
    host_fractional = np.delete(mid_all_frac, mid_muon_idx, axis=0)

    hop_tol_ang = max(float(symprec) * 10.0, 1e-2)
    stabilising_lifted, exchanging_lifted = _classify_hop_operations(
        path_ops, f_start, f_end, lattice, tolerance_ang=hop_tol_ang
    )
    exchanging_hop_ops = _lifted_hop_operations(exchanging_lifted, exchanges=True)
    fixing_hop_ops = _lifted_hop_operations(stabilising_lifted, exchanges=False)
    stabilising_ops = [(rot, trans) for rot, trans, _shift in stabilising_lifted]
    exchanging_ops = [(rot, trans) for rot, trans, _shift in exchanging_lifted]
    hop_group_ops = [*stabilising_ops, *exchanging_ops]
    non_id_hop_ops = [
        (rot, trans) for rot, trans in hop_group_ops if not _is_identity_operation(rot, trans)
    ]

    # Collect unique symmetry-invariant loci (0D, 1D, 2D) from subgroups of G_hop.
    op_subsets: list[list[tuple[np.ndarray, np.ndarray]]] = []
    if non_id_hop_ops:
        op_subsets.append(non_id_hop_ops)
    non_id_stab = [
        op
        for op in stabilising_ops
        if not (
            np.allclose(op[0], np.eye(3), atol=1e-9)
            and np.allclose(op[1] - np.rint(op[1]), 0.0, atol=1e-8)
        )
    ]
    if non_id_stab:
        op_subsets.append(non_id_stab)
    if exchanging_ops:
        op_subsets.append(exchanging_ops)
    for op in non_id_hop_ops:
        op_subsets.append([op])
    for left_op, right_op in combinations(non_id_hop_ops, 2):
        op_subsets.append([left_op, right_op])

    unique_loci: list[tuple[SymmetryLocus, np.ndarray]] = []
    for subset in op_subsets:
        locus = project_to_symmetry_locus(f_mid, subset, lattice)
        if locus is None or locus.dimension >= 3:
            continue
        f_unwrapped = f_mid + np.asarray(
            nearest_image_delta(locus.fractional_position, f_mid, lattice), dtype=float
        )
        r_unwrapped = f_unwrapped @ lattice
        # Check if this exact affine subspace (dimension + anchor + tangent projector) is already seen.
        projector = (
            locus.basis_cartesian.T @ locus.basis_cartesian
            if locus.dimension > 0
            else np.zeros((3, 3), dtype=float)
        )
        duplicate = False
        for prev_locus, prev_r in unique_loci:
            if prev_locus.dimension != locus.dimension:
                continue
            prev_proj = (
                prev_locus.basis_cartesian.T @ prev_locus.basis_cartesian
                if prev_locus.dimension > 0
                else np.zeros((3, 3), dtype=float)
            )
            if not np.allclose(projector, prev_proj, atol=1e-5):
                continue
            diff = r_unwrapped - prev_r
            perp_diff = diff - (projector @ diff)
            if float(np.linalg.norm(perp_diff)) <= 1e-4:
                duplicate = True
                break
        if not duplicate:
            unique_loci.append((locus, r_unwrapped))

    raw_candidates: list[TransitionStateCandidate] = []

    # 1. Symmetry loci from G_hop (0D direct + 1D/2D clearance-optimised in the corridor).
    for locus, r_anchor in unique_loci:
        if locus.dimension == 0:
            if not _in_corridor(r_anchor, r_start, r_end, corridor_radius_ang=corridor_radius):
                continue
            cand = _make_ts_candidate(
                r_anchor,
                locus,
                f_start=f_start,
                f_end=f_end,
                r_start=r_start,
                r_end=r_end,
                lattice=lattice,
                host_fractional=host_fractional,
                path_operations=path_ops,
                exchanging_ops=exchanging_hop_ops,
                fixing_ops=fixing_hop_ops,
                source="symmetry_locus",
                symprec=symprec,
                uep_field=uep_field,
            )
            if cand.clearance_ang > occupancy_tolerance_ang:
                raw_candidates.append(cand)
        else:
            opt_result = _optimize_locus_clearance(
                r_anchor,
                locus.basis_cartesian,
                host_fractional,
                lattice,
                r_start=r_start,
                r_end=r_end,
                corridor_radius_ang=corridor_radius,
                order_origin_fractional=frame_drift,
            )
            if opt_result is None:
                continue
            _u_opt, r_opt, clearance_opt = opt_result
            if clearance_opt <= occupancy_tolerance_ang:
                continue
            if not _in_corridor(r_opt, r_start, r_end, corridor_radius_ang=corridor_radius):
                continue
            # Re-anchor the SymmetryLocus at the optimised position while keeping its subspace.
            f_opt_wrapped = _wrap_fractional_clean(r_opt @ inv_lattice)
            stab_opt = _point_stabiliser_operations(
                f_opt_wrapped, path_ops, lattice, tolerance_ang=max(float(symprec) * 10.0, 1e-3)
            )
            refined_locus = project_to_symmetry_locus(r_opt @ inv_lattice, stab_opt, lattice)
            effective_locus = refined_locus if refined_locus is not None else locus
            if refined_locus is not None:
                f_opt = r_opt @ inv_lattice
                f_snapped = f_opt + np.asarray(
                    nearest_image_delta(refined_locus.fractional_position, f_opt, lattice),
                    dtype=float,
                )
                r_opt = f_snapped @ lattice
            raw_candidates.append(
                _make_ts_candidate(
                    r_opt,
                    effective_locus,
                    f_start=f_start,
                    f_end=f_end,
                    r_start=r_start,
                    r_end=r_end,
                    lattice=lattice,
                    host_fractional=host_fractional,
                    path_operations=path_ops,
                    exchanging_ops=exchanging_hop_ops,
                    fixing_ops=fixing_hop_ops,
                    source="symmetry_locus",
                    symprec=symprec,
                    uep_field=uep_field,
                )
            )

    def _append_geometric_candidate(
        r_point: np.ndarray,
        *,
        source: str,
        require_unoccupied: bool = True,
        idpp_linear_fallback: bool = False,
    ) -> None:
        f_pt = r_point @ inv_lattice
        stab_tol = max(float(symprec) * 10.0, 1e-3)
        stab_ops = _point_stabiliser_operations(f_pt, path_ops, lattice, tolerance_ang=stab_tol)
        locus = project_to_symmetry_locus(f_pt, stab_ops, lattice)
        if locus is None:
            basis = np.eye(3, dtype=float)
            basis.setflags(write=False)
            normals = np.empty((0, 3), dtype=float)
            normals.setflags(write=False)
            wrapped = _wrap_fractional_clean(f_pt)
            locus = SymmetryLocus(
                dimension=3,
                fractional_position=wrapped,
                cartesian_position_ang=tuple(
                    float(v) for v in fractional_to_cartesian(wrapped, lattice)
                ),
                distance_ang=0.0,
                basis_cartesian=basis,
                constraint_normals_cartesian=normals,
                operation_count=1,
            )
            r_snapped = r_point
        else:
            f_snapped = f_pt + np.asarray(
                nearest_image_delta(locus.fractional_position, f_pt, lattice), dtype=float
            )
            r_snapped = f_snapped @ lattice
        cand = _make_ts_candidate(
            r_snapped,
            locus,
            f_start=f_start,
            f_end=f_end,
            r_start=r_start,
            r_end=r_end,
            lattice=lattice,
            host_fractional=host_fractional,
            path_operations=path_ops,
            exchanging_ops=exchanging_hop_ops,
            fixing_ops=fixing_hop_ops,
            source=source,
            symprec=symprec,
            uep_field=uep_field,
            idpp_linear_fallback=idpp_linear_fallback,
        )
        if (not require_unoccupied) or cand.clearance_ang > occupancy_tolerance_ang:
            raw_candidates.append(cand)

    # 2. Unoccupied corridor special Wyckoff positions: the pristine host's, found about
    # the hop with the drift taken out and moved into the hop's frame.
    r_drift = frame_drift @ lattice
    for r_wyckoff in _corridor_special_wyckoff_points(
        pristine_structure,
        supercell_matrix,
        lattice,
        f_start - frame_drift,
        f_end - frame_drift,
        r_start - r_drift,
        r_end - r_drift,
        corridor_radius_ang=corridor_radius,
        occupancy_tolerance_ang=occupancy_tolerance_ang,
        symprec=symprec,
    ):
        _append_geometric_candidate(r_wyckoff + r_drift, source="wyckoff")

    # 3. Voronoi / Delaunay shared-face, shared-edge, and cavity apertures.
    for r_voronoi in _voronoi_aperture_points(
        host_fractional,
        lattice,
        f_start,
        f_end,
        r_start,
        r_end,
        corridor_radius_ang=corridor_radius,
        occupancy_tolerance_ang=occupancy_tolerance_ang,
    ):
        _append_geometric_candidate(r_voronoi, source="voronoi_aperture")

    # 4. IDPP central point along the exact unwrapped hop chord (fallback seed).
    idpp_atoms, idpp_fell_back = _idpp_intermediate_atoms_and_fallback(
        aligned_r_atoms,
        aligned_p_atoms,
        label=reactant_structure.label,
        r_frac=r_unwrapped_frac,
        p_frac=p_unwrapped_frac,
    )
    f_idpp_unwrapped = np.asarray(
        idpp_atoms.get_scaled_positions(wrap=False)[mid_muon_idx], dtype=float
    )
    _append_geometric_candidate(
        f_idpp_unwrapped @ lattice,
        source="idpp_midpoint",
        require_unoccupied=False,
        idpp_linear_fallback=idpp_fell_back,
    )

    # Deduplicate within dedup_tolerance_ang, keeping unoccupied candidates and the
    # highest-symmetry locus first so an occupied fallback never shadows a viable seed.
    raw_candidates.sort(
        key=lambda cand: (
            cand.clearance_ang <= occupancy_tolerance_ang,
            -cand.symmetry_constraint_count,
            -cand.stabilizer_order,
            not cand.exchanges_endpoints,
            -round(cand.clearance_ang, 4),
            round(cand.path_length_ang, 4),
            _method_rank(cand.source),
            _order_key(np.asarray(cand.fractional_position, dtype=float) - frame_drift),
        )
    )
    deduplicated: list[TransitionStateCandidate] = []
    kept_positions: list[Sequence[float]] = []
    for cand in raw_candidates:
        matches = (
            np.flatnonzero(
                nearest_image_within(
                    cand.fractional_position, kept_positions, lattice, float(dedup_tolerance_ang)
                )[0]
            )
            if kept_positions
            else ()
        )
        match = int(matches[0]) if len(matches) else None
        if match is None:
            deduplicated.append(cand)
            kept_positions.append(cand.fractional_position)
        elif _same_hop_position(deduplicated[match], cand, float(dedup_tolerance_ang)):
            deduplicated[match] = _merge_duplicate(deduplicated[match], cand)
        # Otherwise the duplicate is a periodic image of the kept point, a cell away
        # along the hop: it is dropped, and its methods do not describe the kept point.

    judge = CandidateSiteJudge(
        rotations=np.asarray(path_ops[0], dtype=float),
        translations=np.asarray(path_ops[1], dtype=float),
        lattice=lattice,
        start_fractional=np.asarray(f_start, dtype=float),
        end_fractional=np.asarray(f_end, dtype=float),
        determined=symmetry_determined,
        tolerance_ang=hop_tol_ang,
        coincidence_tolerance_ang=ENDPOINT_COINCIDENCE_TOLERANCE_ANG,
        pristine_structure=pristine_structure,
        supercell_matrix=np.asarray(supercell_matrix, dtype=float),
        symprec=float(symprec),
        occupancy_tolerance_ang=float(occupancy_tolerance_ang),
        frame_drift=np.asarray(frame_drift, dtype=float),
    )
    labelled: list[TransitionStateCandidate] = []
    for cand in deduplicated:
        position = judge.judge(cand.unwrapped_fractional_position)
        labelled.append(
            replace(
                cand,
                wyckoff_label=position.wyckoff_label,
                site_symmetry_symbol=position.site_symmetry_symbol,
                site=position.site,
                site_judge=judge,
                coincides_with_endpoint=min(
                    float(
                        np.linalg.norm(
                            np.asarray(cand.unwrapped_fractional_position) @ lattice - endpoint
                        )
                    )
                    for endpoint in (
                        np.asarray(f_start, dtype=float) @ lattice,
                        np.asarray(f_end, dtype=float) @ lattice,
                    )
                )
                <= ENDPOINT_COINCIDENCE_TOLERANCE_ANG,
            )
        )
    labelled.sort(key=transition_state_candidate_rank_key)

    hop_operation_count = len(exchanging_hop_ops) + len(fixing_hop_ops)
    hop_symmetry = _hop_symmetry_of(labelled, determined=symmetry_determined)
    return TransitionStateDiscovery(
        candidates=tuple(labelled),
        hop_symmetry=hop_symmetry,
        hop_operation_count=hop_operation_count,
        symmetry_label=symmetry.label if symmetry is not None else "",
        operations=symmetry.operations if symmetry is not None else None,
        builder=(
            _HopCandidateBuilder(
                lattice=lattice,
                f_start=np.asarray(f_start, dtype=float),
                f_end=np.asarray(f_end, dtype=float),
                host_fractional=host_fractional,
                path_operations=path_ops,
                exchanging_ops=tuple(exchanging_hop_ops),
                fixing_ops=tuple(fixing_hop_ops),
                symprec=float(symprec),
                corridor_radius_ang=corridor_radius,
                judge=judge,
            )
            if symmetry_determined
            else None
        ),
    )


def _hop_symmetry_of(
    candidates: Sequence[TransitionStateCandidate], *, determined: bool
) -> HopSymmetry:
    """What a hop's listed candidates show of its symmetry."""

    if not determined:
        return HopSymmetry.UNDETERMINED
    if any(cand.verdict in CONSTRAINING_VERDICTS for cand in candidates):
        return HopSymmetry.CONSTRAINED
    if candidates and all(
        cand.site is not None and cand.site.operation_count == 1 for cand in candidates
    ):
        return HopSymmetry.IDENTITY_ONLY
    return HopSymmetry.MIXED


def _unwrapped_distance_ang(
    candidate: TransitionStateCandidate, point_cartesian: np.ndarray, lattice: np.ndarray
) -> float:
    """How far ``candidate``'s unwrapped position is from ``point_cartesian``."""

    here = np.asarray(candidate.unwrapped_fractional_position, dtype=float) @ lattice
    return float(np.linalg.norm(here - point_cartesian))


@dataclass(frozen=True, eq=False)
class _HopCandidateBuilder:
    """The hop context discovery built its candidates in, kept to build more later."""

    lattice: np.ndarray
    f_start: np.ndarray
    f_end: np.ndarray
    host_fractional: np.ndarray
    path_operations: SymmetryOperations
    exchanging_ops: tuple[HopOperation, ...]
    fixing_ops: tuple[HopOperation, ...]
    symprec: float
    corridor_radius_ang: float
    judge: CandidateSiteJudge


def _catalogue_images(
    pristine_structure: Structure,
    cell_structure: Structure,
    catalogue: Sequence[tuple[str, Structure]],
    operations: SymmetryOperations | None,
):
    """Yield ``(key, own position, images)`` of each catalogued muon in ``cell_structure``'s frame.

    Each catalogued muon is taken with its cell's rigid host drift removed, its images
    under ``operations`` (the identity alone when ``None``) are taken in the pristine
    frame, and both are moved by ``cell_structure``'s own drift. A structure in another
    cell, or without a muon, is skipped.
    """

    cell = np.asarray(_structure_to_atoms(cell_structure, require_muon=False).cell.array)
    rotations, translations = (
        (np.asarray(operations[0], dtype=float), np.asarray(operations[1], dtype=float))
        if operations is not None
        else (np.eye(3).reshape(1, 3, 3), np.zeros((1, 3), dtype=float))
    )
    cell_drift = cell_host_drift(pristine_structure, cell_structure)
    for key, structure in catalogue:
        try:
            atoms = _structure_to_atoms(structure, require_muon=True)
        except EnergyBarrierError:
            continue
        if not np.allclose(atoms.cell.array, cell, atol=1e-3):
            continue
        muon = _drift_corrected_muon(pristine_structure, structure, atoms)
        images = _wrap_unit(rotations @ muon + translations + cell_drift)
        yield key, _wrap_unit(muon + cell_drift), images


def catalogue_site_candidates(
    discovery: TransitionStateDiscovery,
    *,
    pristine_structure: Structure,
    cell_structure: Structure,
    catalogue: Sequence[tuple[str, Structure]],
    merge_tolerance_ang: float = SITE_IMAGE_MATCH_TOLERANCE_ANG,
    uep_field: UepField | None = None,
) -> tuple[TransitionStateCandidate, ...]:
    """``discovery``'s candidates with the catalogued sites the hop's symmetry swaps it at.

    A catalogued muon, or an image of it under the hop's operations (taken as
    :func:`catalogue_site_matches` takes them), is a candidate when its position is
    judged ``Zero force at midpoint``, ``Exchange axis`` or ``Exchange plane`` by the
    hop's site judge. Each image is taken at its periodic copy nearest the finite
    unwrapped hop (:func:`periodic_images_near_path`) and judged there, against the
    unwrapped endpoints; of copies equally near, the first with one of those verdicts
    is taken. Only positions inside
    discovery's search corridor count, as for every other seed; one on either endpoint
    does not. A position within ``merge_tolerance_ang`` of a candidate already listed
    adds the ``catalogue_site`` method to it, which keeps its own position; otherwise it
    is a new candidate there, found by ``catalogue_site``: the site's relaxed muon with
    the rigid host drift of its own cell taken out and that of ``cell_structure`` put
    in, not projected onto its locus. The result is
    ordered by :func:`transition_state_candidate_rank_key`; a new candidate's UEP is
    read from ``uep_field`` when given. Without the hop's symmetry
    (``discovery.builder`` is ``None``) the candidates are returned unchanged.
    """

    builder = discovery.builder
    if builder is None or not catalogue:
        return discovery.candidates
    lattice = builder.lattice
    inv_lattice = np.linalg.inv(lattice)
    f_start, f_end = builder.f_start, builder.f_end
    r_start, r_end = f_start @ lattice, f_end @ lattice
    stab_tol = max(float(builder.symprec) * 10.0, 1e-3)
    tolerance = float(merge_tolerance_ang)

    candidates = list(discovery.candidates)
    merged: set[int] = set()
    added: list[TransitionStateCandidate] = []
    for _key, _own, images in _catalogue_images(
        pristine_structure, cell_structure, catalogue, discovery.operations
    ):
        # Every copy within the corridor's radius of the finite hop, by image.
        near: dict[int, list[np.ndarray]] = {}
        for index, translation in periodic_images_near_path(
            images, lattice, (r_start, r_end), builder.corridor_radius_ang
        ):
            near.setdefault(index, []).append(images[index] + np.asarray(translation, float))
        for copies in near.values():
            distances = np.array(
                [_segment_distance_ang(copy @ lattice, r_start, r_end) for copy in copies]
            )
            # Copies equally near a hop longer than the cell: the one on its swap element.
            tied = [
                copies[index]
                for index in np.flatnonzero(distances <= distances.min() + 1e-6)
                if _in_corridor(
                    copies[index] @ lattice,
                    r_start,
                    r_end,
                    corridor_radius_ang=builder.corridor_radius_ang,
                )
                and min(
                    float(np.linalg.norm(copies[index] @ lattice - r_start)),
                    float(np.linalg.norm(copies[index] @ lattice - r_end)),
                )
                > ENDPOINT_COINCIDENCE_TOLERANCE_ANG
            ]
            f_point = next(
                (
                    copy
                    for copy in tied
                    if builder.judge.judge(copy, label=False).site.verdict
                    in ZERO_ALONG_HOP_VERDICTS
                ),
                None,
            )
            if f_point is None:
                continue
            r_point = f_point @ lattice
            if any(_unwrapped_distance_ang(c, r_point, lattice) <= tolerance for c in added):
                continue
            listed = next(
                (
                    index
                    for index, c in enumerate(candidates)
                    if _unwrapped_distance_ang(c, r_point, lattice) <= tolerance
                ),
                None,
            )
            if listed is not None:
                merged.add(listed)
                continue
            stab_ops = _point_stabiliser_operations(
                _wrap_fractional_clean(f_point),
                builder.path_operations,
                lattice,
                tolerance_ang=stab_tol,
            )
            locus = project_to_symmetry_locus(f_point, stab_ops, lattice)
            if locus is None:
                basis = np.eye(3, dtype=float)
                basis.setflags(write=False)
                normals = np.empty((0, 3), dtype=float)
                normals.setflags(write=False)
                wrapped = _wrap_fractional_clean(f_point)
                locus = SymmetryLocus(
                    dimension=3,
                    fractional_position=wrapped,
                    cartesian_position_ang=tuple(
                        float(v) for v in fractional_to_cartesian(wrapped, lattice)
                    ),
                    distance_ang=0.0,
                    basis_cartesian=basis,
                    constraint_normals_cartesian=normals,
                    operation_count=1,
                )
            candidate = _make_ts_candidate(
                r_point,
                locus,
                f_start=f_start,
                f_end=f_end,
                r_start=r_start,
                r_end=r_end,
                lattice=lattice,
                host_fractional=builder.host_fractional,
                path_operations=builder.path_operations,
                exchanging_ops=builder.exchanging_ops,
                fixing_ops=builder.fixing_ops,
                source="catalogue_site",
                symprec=builder.symprec,
                uep_field=uep_field,
            )
            labelled = builder.judge.judge(r_point @ inv_lattice)
            added.append(
                replace(
                    candidate,
                    wyckoff_label=labelled.wyckoff_label,
                    site_symmetry_symbol=labelled.site_symmetry_symbol,
                    site=labelled.site,
                    site_judge=builder.judge,
                )
            )
    if not merged and not added:
        return discovery.candidates
    for index in merged:
        kept = candidates[index]
        methods = tuple(sorted({*kept.generating_methods, "catalogue_site"}, key=_method_rank))
        candidates[index] = replace(kept, generating_methods=methods)
    return tuple(sorted([*candidates, *added], key=transition_state_candidate_rank_key))


def catalogue_site_matches(
    *,
    pristine_structure: Structure,
    cell_structure: Structure,
    positions: Sequence[Sequence[float]],
    catalogue: Sequence[tuple[str, Structure]],
    operations: SymmetryOperations | None,
    match_tolerance_ang: float = SITE_IMAGE_MATCH_TOLERANCE_ANG,
) -> tuple[tuple[CatalogueMatch, ...], ...]:
    """Return, for each position, the catalogued sites within ``match_tolerance_ang`` of it.

    ``positions`` are fractional coordinates of ``cell_structure``'s cell, such as a
    hop's transition-state candidates. ``catalogue`` holds ``(key, relaxed
    structure)`` pairs; a structure in another cell is not compared, as
    :func:`magnetic_counterparts` does not compare one. Each catalogued muon is taken
    with its cell's rigid host drift removed, with every image of it under
    ``operations`` (the hop operations of :class:`TransitionStateDiscovery`, or the
    identity alone when they are ``None``), then moved by ``cell_structure``'s own
    drift into the frame ``positions`` are in. A site matches a position when its own
    position lies within ``match_tolerance_ang`` of it (minimum image), with that
    distance; otherwise when one of its images does, as a ``symmetry_copy`` with
    the nearest image's distance. Each position's matches are nearest first.
    """

    points = np.asarray(positions, dtype=float).reshape(-1, 3)
    if not len(points):
        return ()
    cell = np.asarray(_structure_to_atoms(cell_structure, require_muon=False).cell.array)
    found: list[list[CatalogueMatch]] = [[] for _ in range(len(points))]
    tolerance = float(match_tolerance_ang)
    for key, own_wrapped, images in _catalogue_images(
        pristine_structure, cell_structure, catalogue, operations
    ):
        to_images = np.linalg.norm(nearest_image_delta_matrix(points, images, cell) @ cell, axis=-1)
        nearest = to_images.min(axis=1)
        own_position = own_wrapped.reshape(1, 3)
        own = np.linalg.norm(
            nearest_image_delta_matrix(points, own_position, cell)[:, 0] @ cell, axis=-1
        )
        for index in np.nonzero(nearest <= tolerance)[0]:
            at_own = bool(own[index] <= tolerance)
            found[int(index)].append(
                CatalogueMatch(
                    key=key,
                    # The distance to the image the match names.
                    distance_ang=float(own[index] if at_own else nearest[index]),
                    symmetry_copy=not at_own,
                )
            )
    return tuple(
        tuple(sorted(matches, key=lambda match: (match.distance_ang, match.key)))
        for matches in found
    )


def evaluate_locus_position(
    locus: SymmetryLocus,
    coordinates_ang: Sequence[float],
    structure: Structure,
    *,
    anchor_cartesian_ang: Sequence[float] | None = None,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    uep_field: UepField | None = None,
) -> LocusEvaluation:
    """Evaluate host clearance and optional UEP/path metrics at ``coordinates_ang`` on ``locus``."""

    coords = np.asarray(tuple(float(value) for value in coordinates_ang), dtype=float).reshape(-1)
    if len(coords) != locus.dimension:
        raise EnergyBarrierError(
            f"Expected {plural(locus.dimension, 'locus coordinate')}; received {len(coords)}."
        )
    if not np.all(np.isfinite(coords)):
        raise EnergyBarrierError("Locus coordinates must be finite.")

    lattice = lattice_matrix(structure.lattice_vectors, error=EnergyBarrierError)
    inv_lattice = np.linalg.inv(lattice)
    anchor, r_start, r_end = _locus_anchor_in_hop_frame(
        locus,
        lattice,
        anchor_cartesian_ang=anchor_cartesian_ang,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
    )
    offset = coords @ locus.basis_cartesian if locus.dimension > 0 else np.zeros(3, dtype=float)
    r_cart = anchor + offset
    f_unwrapped = r_cart @ inv_lattice
    f_wrapped = _wrap_fractional_clean(f_unwrapped)
    host_frac = _host_positions_fractional(structure)
    clearance = float(_host_clearances_ang(f_unwrapped.reshape(1, 3), host_frac, lattice)[0])

    path_length: float | None = None
    reaction_coord: float | None = None
    lateral: float | None = None
    if r_start is not None and r_end is not None:
        path_length, reaction_coord, lateral = _hop_metrics(r_cart, r_start, r_end)

    uep_value = (
        None
        if uep_field is None
        else float(_evaluate_uep_potential(f_unwrapped.reshape(1, 3), lattice, uep_field)[0])
    )
    return LocusEvaluation(
        coordinates_ang=tuple(float(value) for value in coords),
        fractional_position=f_wrapped,
        unwrapped_fractional_position=(
            float(f_unwrapped[0]),
            float(f_unwrapped[1]),
            float(f_unwrapped[2]),
        ),
        cartesian_position_ang=(float(r_cart[0]), float(r_cart[1]), float(r_cart[2])),
        clearance_ang=clearance,
        uep_potential_ev=uep_value,
        path_length_ang=path_length,
        reaction_coordinate=reaction_coord,
        lateral_offset_ang=lateral,
    )


def _sample_hop_pathway(
    lattice: np.ndarray,
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    *,
    via_fractional: Sequence[float] | None,
    n_points: int,
    preserve_via_image: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if int(n_points) < 2:
        raise EnergyBarrierError("Hop profiles require at least two sample points.")
    f_start, f_end = _unwrapped_hop_endpoints(start_fractional, end_fractional, lattice)
    r_start = f_start @ lattice
    r_end = f_end @ lattice
    inv_lattice = np.linalg.inv(lattice)

    if via_fractional is None:
        s_grid = np.linspace(0.0, 1.0, int(n_points))
        cart = r_start[None, :] + s_grid[:, None] * (r_end - r_start)[None, :]
        total_len = float(np.linalg.norm(r_end - r_start))
        distances = s_grid * total_len
    else:
        via_raw = np.asarray(via_fractional, dtype=float).reshape(3)
        if not np.all(np.isfinite(via_raw)):
            raise EnergyBarrierError("via_fractional must contain finite fractional coordinates.")
        if preserve_via_image or _is_explicit_periodic_image(via_raw):
            f_via = via_raw
        else:
            f_mid = 0.5 * (f_start + f_end)
            f_via = f_mid + np.asarray(nearest_image_delta(via_raw, f_mid, lattice), dtype=float)
        r_via = f_via @ lattice
        len_1 = float(np.linalg.norm(r_via - r_start))
        len_2 = float(np.linalg.norm(r_end - r_via))
        total_len = len_1 + len_2
        if total_len <= 1e-12:
            s_grid = np.linspace(0.0, 1.0, int(n_points))
            cart = np.repeat(r_start[None, :], int(n_points), axis=0)
            distances = np.zeros(int(n_points), dtype=float)
        else:
            s_grid = np.linspace(0.0, 1.0, int(n_points))
            distances = s_grid * total_len
            cart = np.empty((int(n_points), 3), dtype=float)
            for index, dist in enumerate(distances):
                if len_1 > 1e-12 and dist <= len_1:
                    alpha = float(dist / len_1)
                    cart[index] = (1.0 - alpha) * r_start + alpha * r_via
                elif len_2 > 1e-12:
                    alpha = float((dist - len_1) / len_2)
                    cart[index] = (1.0 - alpha) * r_via + alpha * r_end
                else:
                    cart[index] = r_end
    frac = cart @ inv_lattice
    return s_grid, distances, frac, cart


def hop_clearance_profile(
    structure: Structure,
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    *,
    via_fractional: Sequence[float] | None = None,
    n_points: int = 51,
    preserve_via_image: bool = False,
) -> HopProfile:
    """Sample nearest-host-atom clearance (Å) along a muon hop or two-segment pathway."""

    lattice = lattice_matrix(structure.lattice_vectors, error=EnergyBarrierError)
    host_frac = _host_positions_fractional(structure)
    s_grid, distances, frac, cart = _sample_hop_pathway(
        lattice,
        start_fractional,
        end_fractional,
        via_fractional=via_fractional,
        n_points=n_points,
        preserve_via_image=preserve_via_image,
    )
    clearances = _host_clearances_ang(frac, host_frac, lattice)
    return HopProfile(
        reaction_coordinates=tuple(float(v) for v in s_grid),
        distances_ang=tuple(float(v) for v in distances),
        fractional_positions=tuple((float(r[0]), float(r[1]), float(r[2])) for r in frac),
        cartesian_positions_ang=tuple((float(r[0]), float(r[1]), float(r[2])) for r in cart),
        values=tuple(float(v) for v in clearances),
        unit="Å",
    )


def hop_uep_profile(
    uep_field: UepField,
    start_fractional: Sequence[float],
    end_fractional: Sequence[float],
    *,
    lattice_vectors: Sequence[Sequence[float]] | None = None,
    via_fractional: Sequence[float] | None = None,
    n_points: int = 51,
    relative_to_start: bool = False,
    preserve_via_image: bool = False,
) -> HopProfile:
    """Sample total UEP electrostatic potential (eV) along a muon hop or two-segment pathway."""

    lattice = lattice_matrix(
        uep_field.lattice_vectors if lattice_vectors is None else lattice_vectors,
        error=EnergyBarrierError,
    )
    s_grid, distances, frac, cart = _sample_hop_pathway(
        lattice,
        start_fractional,
        end_fractional,
        via_fractional=via_fractional,
        n_points=n_points,
        preserve_via_image=preserve_via_image,
    )
    potentials = _evaluate_uep_potential(frac, lattice, uep_field)
    if relative_to_start and potentials.size:
        potentials = potentials - float(potentials[0])
    return HopProfile(
        reaction_coordinates=tuple(float(v) for v in s_grid),
        distances_ang=tuple(float(v) for v in distances),
        fractional_positions=tuple((float(r[0]), float(r[1]), float(r[2])) for r in frac),
        cartesian_positions_ang=tuple((float(r[0]), float(r[1]), float(r[2])) for r in cart),
        values=tuple(float(v) for v in potentials),
        unit="eV",
    )


def _locus_anchor_in_hop_frame(
    locus: SymmetryLocus,
    lattice: np.ndarray,
    *,
    anchor_cartesian_ang: Sequence[float] | None,
    start_fractional: Sequence[float] | None,
    end_fractional: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if anchor_cartesian_ang is not None:
        anchor = np.asarray(anchor_cartesian_ang, dtype=float).reshape(3)
        if start_fractional is not None and end_fractional is not None:
            f_start, f_end = _unwrapped_hop_endpoints(start_fractional, end_fractional, lattice)
            return anchor, f_start @ lattice, f_end @ lattice
        return anchor, None, None

    if start_fractional is not None and end_fractional is not None:
        f_start, f_end = _unwrapped_hop_endpoints(start_fractional, end_fractional, lattice)
        f_mid = 0.5 * (f_start + f_end)
        f_anchor = f_mid + np.asarray(
            nearest_image_delta(locus.fractional_position, f_mid, lattice), dtype=float
        )
        return f_anchor @ lattice, f_start @ lattice, f_end @ lattice

    return np.asarray(locus.cartesian_position_ang, dtype=float).reshape(3), None, None


def snap_locus_to_max_clearance(
    locus: SymmetryLocus,
    structure: Structure,
    *,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    bounds_ang: Sequence[tuple[float, float]] | None = None,
    corridor_radius_ang: float | None = None,
    anchor_cartesian_ang: Sequence[float] | None = None,
    uep_field: UepField | None = None,
    order_origin_fractional: Sequence[float] | None = None,
) -> LocusEvaluation:
    """Snap a point on ``locus`` to the maximum host-atom clearance within the corridor/bounds.

    Points of equal clearance are taken in the order of their positions less
    ``order_origin_fractional`` (a candidate's frame drift), as discovery takes them.
    """

    lattice = lattice_matrix(structure.lattice_vectors, error=EnergyBarrierError)
    host_frac = _host_positions_fractional(structure)
    anchor, r_start, r_end = _locus_anchor_in_hop_frame(
        locus,
        lattice,
        anchor_cartesian_ang=anchor_cartesian_ang,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
    )
    if bounds_ang is not None:
        if len(bounds_ang) != locus.dimension:
            raise EnergyBarrierError(
                f"Expected {plural(locus.dimension, 'bound pair')} for a {locus.dimension}D locus."
            )
        for low_val, high_val in bounds_ang:
            low_f, high_f = float(low_val), float(high_val)
            if not (np.isfinite(low_f) and np.isfinite(high_f)) or low_f > high_f:
                raise EnergyBarrierError(
                    "Each locus bound pair must contain finite (low, high) values with low <= high."
                )
    opt_result = _optimize_locus_clearance(
        anchor,
        locus.basis_cartesian,
        host_frac,
        lattice,
        r_start=r_start,
        r_end=r_end,
        bounds_ang=bounds_ang,
        corridor_radius_ang=corridor_radius_ang,
        order_origin_fractional=(
            None
            if order_origin_fractional is None
            else np.asarray(order_origin_fractional, dtype=float)
        ),
    )
    if opt_result is None:
        raise EnergyBarrierError("No point on the locus lies within the requested search region.")
    u_opt, _r_opt, _clr = opt_result
    return evaluate_locus_position(
        locus,
        u_opt,
        structure,
        anchor_cartesian_ang=anchor,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
        uep_field=uep_field,
    )


def snap_locus_to_uep_optimum(
    locus: SymmetryLocus,
    structure: Structure,
    uep_field: UepField,
    *,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    bounds_ang: Sequence[tuple[float, float]] | None = None,
    corridor_radius_ang: float | None = None,
    anchor_cartesian_ang: Sequence[float] | None = None,
    mode: Literal["auto", "minimum", "maximum", "saddle"] = "auto",
    min_clearance_ang: float = 0.25,
) -> LocusEvaluation:
    """Snap a point on ``locus`` to its UEP optimum (minimum, maximum, or minimax saddle).

    In ``mode="auto"``:

    - transverse loci (orthogonal to the hop chord) minimise the UEP potential;
    - longitudinal 1D loci (along the hop chord) maximise the UEP potential away
      from host cores;
    - longitudinal 2D/3D loci solve the minimax mountain-pass problem
      ``max_longitudinal min_transverse V``.
    """

    min_clr = float(min_clearance_ang)
    if not np.isfinite(min_clr) or min_clr < 0.0:
        raise EnergyBarrierError("min_clearance_ang must be a non-negative finite distance.")

    lattice = lattice_matrix(structure.lattice_vectors, error=EnergyBarrierError)
    inv_lattice = np.linalg.inv(lattice)
    host_frac = _host_positions_fractional(structure)
    anchor, r_start, r_end = _locus_anchor_in_hop_frame(
        locus,
        lattice,
        anchor_cartesian_ang=anchor_cartesian_ang,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
    )
    dim = locus.dimension
    if bounds_ang is not None:
        if len(bounds_ang) != dim:
            raise EnergyBarrierError(f"Expected {plural(dim, 'bound pair')} for a {dim}D locus.")
        for low_val, high_val in bounds_ang:
            low_f, high_f = float(low_val), float(high_val)
            if not (np.isfinite(low_f) and np.isfinite(high_f)) or low_f > high_f:
                raise EnergyBarrierError(
                    "Each locus bound pair must contain finite (low, high) values with low <= high."
                )

    if mode not in ("auto", "minimum", "maximum", "saddle"):
        raise EnergyBarrierError(
            f"Unsupported UEP snapping mode {mode!r}; expected 'auto', 'minimum', 'maximum', or 'saddle'."
        )
    if mode == "saddle" and dim < 2:
        raise EnergyBarrierError(
            "Saddle UEP snapping requires a 2D or 3D locus with a non-orthogonal hop direction; "
            "choose mode='minimum' or mode='maximum'."
        )

    if dim == 0:
        evaluation = evaluate_locus_position(
            locus,
            (),
            structure,
            anchor_cartesian_ang=anchor,
            start_fractional=start_fractional,
            end_fractional=end_fractional,
            uep_field=uep_field,
        )
        if evaluation.clearance_ang < min_clr:
            raise EnergyBarrierError(
                "No point on the locus satisfies the minimum host clearance constraint."
            )
        return evaluation

    has_corridor = r_start is not None and r_end is not None and bounds_ang is None
    hop_hat: np.ndarray | None = None
    hop_len = 0.0
    if r_start is not None and r_end is not None:
        hop_vec = r_end - r_start
        hop_len = float(np.linalg.norm(hop_vec))
        if hop_len <= 1e-12:
            raise EnergyBarrierError("Hop start and end positions must be distinct.")
        hop_hat = hop_vec / hop_len

    radius = (
        float(corridor_radius_ang)
        if corridor_radius_ang is not None
        else (
            _default_corridor_radius_ang(hop_len, lattice)
            if has_corridor
            else float(
                min(0.5 * shortest_translation_length(lattice, error=EnergyBarrierError), 2.0)
            )
        )
    )

    resolved_mode = mode
    if mode == "auto":
        if hop_hat is None:
            resolved_mode = "minimum"
        else:
            long_frac = float(np.linalg.norm(locus.basis_cartesian @ hop_hat))
            if long_frac < 0.2:
                resolved_mode = "minimum"
            elif dim == 1:
                resolved_mode = "maximum"
            else:
                resolved_mode = "saddle"

    def _inside(coords: np.ndarray) -> bool:
        if bounds_ang is not None:
            return all(
                float(low) - 1e-9 <= float(v) <= float(high) + 1e-9
                for v, (low, high) in zip(coords, bounds_ang, strict=True)
            )
        if has_corridor and r_start is not None and r_end is not None:
            return _in_corridor(
                anchor + coords @ locus.basis_cartesian,
                r_start,
                r_end,
                corridor_radius_ang=radius,
            )
        return float(np.linalg.norm(coords)) <= radius + 1e-9

    def _eval_potential_scalar(coords: np.ndarray) -> float:
        r_pt = anchor + coords @ locus.basis_cartesian
        f_pt = (r_pt @ inv_lattice).reshape(1, 3)
        return float(_evaluate_uep_potential(f_pt, lattice, uep_field)[0])

    # Handle minimax saddle for dim >= 2 along hop_hat; never silently fall through to maximum.
    if resolved_mode == "saddle":
        if dim < 2 or hop_hat is None:
            raise EnergyBarrierError(
                "Saddle UEP snapping requires a 2D or 3D locus with explicit hop endpoints; "
                "pass start_fractional and end_fractional or choose mode='minimum' or mode='maximum'."
            )
        proj = locus.basis_cartesian @ hop_hat
        proj_norm = float(np.linalg.norm(proj))
        if proj_norm <= 1e-6:
            raise EnergyBarrierError(
                "Saddle UEP snapping requires a locus with a non-orthogonal hop direction; "
                "choose mode='minimum' or mode='maximum' for a transverse locus."
            )
        e_par = (proj @ locus.basis_cartesian) / proj_norm
        # Orthonormal complement of e_par inside span(basis_cartesian)
        perp_rows: list[np.ndarray] = []
        for row in locus.basis_cartesian:
            cand_v = row - float(np.dot(row, e_par)) * e_par
            for prev in perp_rows:
                cand_v = cand_v - float(np.dot(cand_v, prev)) * prev
            norm_v = float(np.linalg.norm(cand_v))
            if norm_v > 1e-8:
                perp_rows.append(cand_v / norm_v)
        perp_basis = np.asarray(perp_rows, dtype=float).reshape(-1, 3)

        n_perp = perp_basis.shape[0]
        if bounds_ang is not None:
            corner_axes = [[float(low), float(high)] for low, high in bounds_ang]
            corner_mesh = np.meshgrid(*corner_axes, indexing="ij")
            corners_u = np.stack([g.ravel() for g in corner_mesh], axis=-1)
            corners_rel = corners_u @ locus.basis_cartesian
            par_vals = corners_rel @ e_par
            perp_vals = corners_rel @ perp_basis.T
            center_cart = anchor
            u_lo_global = float(np.min(par_vals))
            u_hi_global = float(np.max(par_vals))
            t_bounds_global = [
                (float(np.min(perp_vals[:, axis])), float(np.max(perp_vals[:, axis])))
                for axis in range(n_perp)
            ]
            e_par_u: np.ndarray | None = locus.basis_cartesian @ e_par
            perp_u: np.ndarray | None = locus.basis_cartesian @ perp_basis.T
        else:
            center_cart = (
                anchor
                + ((0.5 * (r_start + r_end) - anchor) @ locus.basis_cartesian.T)
                @ locus.basis_cartesian
                if has_corridor and r_start is not None and r_end is not None
                else anchor
            )
            s_span = 0.42 * hop_len if has_corridor else radius
            u_lo_global = -s_span
            u_hi_global = s_span
            t_bounds_global = [(-radius, radius) for _ in range(n_perp)]
            e_par_u = None
            perp_u = None

        def _axis_samples(low_val: float, high_val: float, count: int) -> np.ndarray:
            if high_val - low_val <= 1e-12:
                return np.array([low_val], dtype=float)
            return np.linspace(low_val, high_val, count)

        def _slice_bounds_1d(u_par_val: float) -> tuple[float, float] | None:
            if bounds_ang is None:
                return t_bounds_global[0]
            assert e_par_u is not None and perp_u is not None
            t_lo = -float("inf")
            t_hi = float("inf")
            for axis, (low_val, high_val) in enumerate(bounds_ang):
                coeff = float(perp_u[axis, 0])
                base = u_par_val * float(e_par_u[axis])
                low_f, high_f = float(low_val), float(high_val)
                if abs(coeff) <= 1e-12:
                    if not (low_f - 1e-9 <= base <= high_f + 1e-9):
                        return None
                else:
                    b1 = (low_f - base) / coeff
                    b2 = (high_f - base) / coeff
                    t_lo = max(t_lo, min(b1, b2))
                    t_hi = min(t_hi, max(b1, b2))
            if t_lo > t_hi + 1e-9:
                return None
            return (t_lo, max(t_lo, t_hi))

        def _run_saddle_grid(
            u_vals: np.ndarray,
            t_window: list[tuple[float, float]] | None,
            n_trans: int,
        ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
            best_slice_energy = -float("inf")
            best_u_coords: np.ndarray | None = None
            best_u_par_val = 0.0
            best_t_vec: np.ndarray | None = None
            best_t_step: np.ndarray | None = None

            fixed_trans_grid: np.ndarray | None = None
            fixed_t_step: np.ndarray | None = None
            if n_perp > 1 or bounds_ang is None:
                axes_ranges = t_window if t_window is not None else t_bounds_global
                trans_axes = [
                    _axis_samples(low_v, high_v, n_trans) for low_v, high_v in axes_ranges
                ]
                fixed_t_step = np.array(
                    [
                        (high_v - low_v) / max(len(ax) - 1, 1)
                        for (low_v, high_v), ax in zip(axes_ranges, trans_axes, strict=True)
                    ],
                    dtype=float,
                )
                trans_mesh = np.meshgrid(*trans_axes, indexing="ij")
                fixed_trans_grid = np.stack([g.ravel() for g in trans_mesh], axis=-1)

            for u_par in u_vals:
                u_par_f = float(u_par)
                if n_perp == 1 and bounds_ang is not None:
                    slice_range = _slice_bounds_1d(u_par_f)
                    if slice_range is None:
                        continue
                    t_lo, t_hi = slice_range
                    if t_window is not None:
                        t_lo = max(t_lo, t_window[0][0])
                        t_hi = min(t_hi, t_window[0][1])
                        if t_lo > t_hi + 1e-9:
                            continue
                    t_hi = max(t_lo, t_hi)
                    t_axis = _axis_samples(t_lo, t_hi, n_trans)
                    slice_trans = t_axis.reshape(-1, 1)
                    slice_step = np.array([(t_hi - t_lo) / max(len(t_axis) - 1, 1)], dtype=float)
                else:
                    assert fixed_trans_grid is not None and fixed_t_step is not None
                    slice_trans = fixed_trans_grid
                    slice_step = fixed_t_step

                r_slice = center_cart[None, :] + u_par_f * e_par[None, :] + slice_trans @ perp_basis
                coords_slice = (r_slice - anchor[None, :]) @ locus.basis_cartesian.T
                valid = np.array([_inside(c) for c in coords_slice], dtype=bool)
                if not np.any(valid):
                    continue
                r_valid = r_slice[valid]
                c_valid = coords_slice[valid]
                t_valid = slice_trans[valid]
                f_valid = r_valid @ inv_lattice
                clr = _host_clearances_ang(f_valid, host_frac, lattice)
                clear_mask = clr >= min_clr
                if not np.any(clear_mask):
                    continue
                f_valid = f_valid[clear_mask]
                c_valid = c_valid[clear_mask]
                t_valid = t_valid[clear_mask]
                pots = _evaluate_uep_potential(f_valid, lattice, uep_field)
                min_idx = int(np.argmin(pots))
                slice_min_e = float(pots[min_idx])
                if slice_min_e > best_slice_energy:
                    best_slice_energy = slice_min_e
                    best_u_coords = c_valid[min_idx].copy()
                    best_u_par_val = u_par_f
                    best_t_vec = t_valid[min_idx].copy()
                    best_t_step = slice_step.copy()

            if best_u_coords is None or best_t_vec is None or best_t_step is None:
                return None
            return best_u_coords, best_u_par_val, best_t_vec, best_t_step

        coarse_u = _axis_samples(u_lo_global, u_hi_global, 21)
        coarse_n_trans = 15 if n_perp == 1 else (9 if bounds_ang is not None else 7)
        coarse_res = _run_saddle_grid(coarse_u, None, coarse_n_trans)
        if coarse_res is None:
            raise EnergyBarrierError(
                "No point on the locus satisfies the search region and minimum host clearance constraints."
            )
        best_u_saddle, best_u_par, best_t_perp, best_t_step = coarse_res
        cur_u_step = (u_hi_global - u_lo_global) / max(len(coarse_u) - 1, 1)

        # Follow the coarse minimax pass with zoomed sub-grid pass(es) around the winning saddle
        # to eliminate coarse-mesh discretisation error without minimax solver oscillation.
        zoom_schedule = ((15, 15, 1.5),) if n_perp == 1 else ((9, 7, 1.15), (9, 7, 1.15))
        for n_u_zoom, n_t_zoom, half_steps in zoom_schedule:
            u_zoom_lo = max(u_lo_global, best_u_par - half_steps * cur_u_step)
            u_zoom_hi = min(u_hi_global, best_u_par + half_steps * cur_u_step)
            u_zoom = _axis_samples(u_zoom_lo, u_zoom_hi, n_u_zoom)
            t_zoom_window = [
                (
                    max(
                        t_bounds_global[axis][0],
                        float(best_t_perp[axis]) - half_steps * float(best_t_step[axis]),
                    ),
                    min(
                        t_bounds_global[axis][1],
                        float(best_t_perp[axis]) + half_steps * float(best_t_step[axis]),
                    ),
                )
                for axis in range(n_perp)
            ]
            zoom_res = _run_saddle_grid(u_zoom, t_zoom_window, n_t_zoom)
            if zoom_res is None:
                break
            best_u_saddle, best_u_par, best_t_perp, best_t_step = zoom_res
            cur_u_step = (u_zoom_hi - u_zoom_lo) / max(len(u_zoom) - 1, 1)

        return evaluate_locus_position(
            locus,
            best_u_saddle,
            structure,
            anchor_cartesian_ang=anchor,
            start_fractional=start_fractional,
            end_fractional=end_fractional,
            uep_field=uep_field,
        )

    # 1D or general minimum/maximum mode
    sign = 1.0 if resolved_mode == "minimum" else -1.0
    if dim == 1:
        if bounds_ang is not None:
            low, high = float(bounds_ang[0][0]), float(bounds_ang[0][1])
        elif has_corridor and r_start is not None and r_end is not None:
            interval = _locus_interval_1d(
                anchor, locus.basis_cartesian[0], r_start, r_end, corridor_radius_ang=radius
            )
            if interval is None:
                raise EnergyBarrierError(
                    "No point on the locus lies within the requested search corridor."
                )
            low, high = interval
        else:
            low, high = -radius, radius

        grid_u = np.linspace(low, high, 31)
        cart_grid = anchor[None, :] + grid_u[:, None] * locus.basis_cartesian[0][None, :]
        frac_grid = cart_grid @ inv_lattice
        clearances = _host_clearances_ang(frac_grid, host_frac, lattice)
        valid_indices = np.flatnonzero(clearances >= min_clr)
        if valid_indices.size == 0:
            raise EnergyBarrierError(
                "No point on the locus satisfies the minimum host clearance constraint."
            )
        potentials = _evaluate_uep_potential(frac_grid[valid_indices], lattice, uep_field)
        best_local = int(np.argmin(sign * potentials))
        best_idx = int(valid_indices[best_local])
        best_u = float(grid_u[best_idx])
        best_val = sign * float(potentials[best_local])

        if high - low > 1e-7:
            step = (high - low) / 30.0
            sub_low = max(low, best_u - step)
            sub_high = min(high, best_u + step)

            def obj_1d(val: float) -> float:
                r_pt = anchor + float(val) * locus.basis_cartesian[0]
                f_pt = (r_pt @ inv_lattice).reshape(1, 3)
                clr = float(_host_clearances_ang(f_pt, host_frac, lattice)[0])
                if clr < min_clr:
                    return 1e9 + (min_clr - clr) * 1e6
                return sign * float(_evaluate_uep_potential(f_pt, lattice, uep_field)[0])

            opt = minimize_scalar(
                obj_1d, bounds=(sub_low, sub_high), method="bounded", options={"xatol": 1e-5}
            )
            opt_x = float(opt.x)
            opt_r = anchor + opt_x * locus.basis_cartesian[0]
            opt_clr = float(
                _host_clearances_ang((opt_r @ inv_lattice).reshape(1, 3), host_frac, lattice)[0]
            )
            if opt_clr >= min_clr and float(opt.fun) < best_val:
                best_u = opt_x
        return evaluate_locus_position(
            locus,
            (best_u,),
            structure,
            anchor_cartesian_ang=anchor,
            start_fractional=start_fractional,
            end_fractional=end_fractional,
            uep_field=uep_field,
        )

    # dim == 2 or dim == 3, minimum or maximum
    if bounds_ang is not None:
        axes = [
            np.linspace(float(low), float(high), 15 if dim == 2 else 7) for low, high in bounds_ang
        ]
    elif has_corridor and r_start is not None and r_end is not None:
        u_center = (0.5 * (r_start + r_end) - anchor) @ locus.basis_cartesian.T
        span = float(np.hypot(0.5 * hop_len, radius))
        axes = [
            np.linspace(
                float(u_center[axis]) - span, float(u_center[axis]) + span, 15 if dim == 2 else 7
            )
            for axis in range(dim)
        ]
    else:
        axes = [np.linspace(-radius, radius, 15 if dim == 2 else 7) for _ in range(dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    candidates = np.stack([g.ravel() for g in mesh], axis=-1)
    valid_mask = np.array([_inside(c) for c in candidates], dtype=bool)
    candidates = candidates[valid_mask]
    if len(candidates) == 0:
        raise EnergyBarrierError("No point on the locus lies within the requested search region.")
    cart_all = anchor[None, :] + candidates @ locus.basis_cartesian
    frac_all = cart_all @ inv_lattice
    clearances = _host_clearances_ang(frac_all, host_frac, lattice)
    valid_idx = np.flatnonzero(clearances >= min_clr)
    if valid_idx.size == 0:
        raise EnergyBarrierError(
            "No point on the locus satisfies the minimum host clearance constraint."
        )
    potentials = _evaluate_uep_potential(frac_all[valid_idx], lattice, uep_field)
    best_local = int(np.argmin(sign * potentials))
    best_idx = int(valid_idx[best_local])
    best_u_vec = candidates[best_idx].copy()
    best_val = sign * float(potentials[best_local])

    def obj_nd(vec: np.ndarray) -> float:
        arr = np.asarray(vec, dtype=float)
        if not _inside(arr):
            return 1e9 + float(np.linalg.norm(arr - best_u_vec))
        r_pt = anchor + arr @ locus.basis_cartesian
        f_pt = (r_pt @ inv_lattice).reshape(1, 3)
        clr = float(_host_clearances_ang(f_pt, host_frac, lattice)[0])
        if clr < min_clr:
            return 1e9 + (min_clr - clr) * 1e6
        return sign * float(_evaluate_uep_potential(f_pt, lattice, uep_field)[0])

    result = minimize(
        obj_nd,
        best_u_vec,
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 120},
    )
    cand_vec = np.asarray(result.x, dtype=float)
    if _inside(cand_vec):
        r_pt = anchor + cand_vec @ locus.basis_cartesian
        clr = float(_host_clearances_ang((r_pt @ inv_lattice).reshape(1, 3), host_frac, lattice)[0])
        if clr >= min_clr and sign * _eval_potential_scalar(cand_vec) < best_val:
            best_u_vec = cand_vec

    return evaluate_locus_position(
        locus,
        best_u_vec,
        structure,
        anchor_cartesian_ang=anchor,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
        uep_field=uep_field,
    )


def clip_plane_to_cell_mesh(
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    anchor_cartesian_ang: Sequence[float] | None = None,
    anchor_fractional: Sequence[float] | None = None,
    normal_cartesian: Sequence[float] | None = None,
    normal_fractional: Sequence[float] | None = None,
    locus: SymmetryLocus | None = None,
    cell_origin_fractional: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...],
]:
    """Clip a plane against the cell parallelepiped into ``(vertices, faces, border_segments)``.

    Returns Cartesian ``vertices`` of shape ``(K, 3)``, triangle ``faces`` of
    shape ``(M, 3)`` suitable for :meth:`AtomicStructureViewer.set_isosurfaces`,
    and closed-loop ``border_segments`` ``((start, end), ...)`` suitable for
    :meth:`AtomicStructureViewer.set_line_overlays`. Returns empty arrays and an
    empty tuple when the plane does not intersect the cell in a polygon.
    """

    lattice = lattice_matrix(lattice_vectors, error=EnergyBarrierError)
    inv_lattice = np.linalg.inv(lattice)

    if locus is not None:
        if locus.dimension != 2 or locus.constraint_normals_cartesian.shape != (1, 3):
            raise EnergyBarrierError("clip_plane_to_cell_mesh requires a 2D SymmetryLocus.")
        if anchor_cartesian_ang is None and anchor_fractional is None:
            anchor_cartesian_ang = locus.cartesian_position_ang
        if normal_cartesian is None and normal_fractional is None:
            normal_cartesian = locus.constraint_normals_cartesian[0]

    if (anchor_cartesian_ang is None) == (anchor_fractional is None):
        raise EnergyBarrierError(
            "Provide exactly one of anchor_cartesian_ang or anchor_fractional."
        )
    if (normal_cartesian is None) == (normal_fractional is None):
        raise EnergyBarrierError("Provide exactly one of normal_cartesian or normal_fractional.")

    if anchor_fractional is not None:
        f_anchor = np.asarray(anchor_fractional, dtype=float).reshape(3)
    else:
        assert anchor_cartesian_ang is not None
        f_anchor = np.asarray(anchor_cartesian_ang, dtype=float).reshape(3) @ inv_lattice

    if normal_cartesian is not None:
        n_cart = np.asarray(normal_cartesian, dtype=float).reshape(3)
        n_cart_norm = float(np.linalg.norm(n_cart))
        if n_cart_norm <= 1e-12:
            raise EnergyBarrierError("Plane normal must have non-zero length.")
        n_cart = n_cart / n_cart_norm
        n_frac = lattice @ n_cart
    else:
        assert normal_fractional is not None
        n_frac = np.asarray(normal_fractional, dtype=float).reshape(3)
        if float(np.linalg.norm(n_frac)) <= 1e-12:
            raise EnergyBarrierError("Plane normal must have non-zero length.")
        n_cart = np.linalg.solve(lattice, n_frac)
        n_cart = n_cart / float(np.linalg.norm(n_cart))

    n_frac_norm = float(np.linalg.norm(n_frac))
    if n_frac_norm <= 1e-12:
        raise EnergyBarrierError("Plane normal must have non-zero length.")
    n_frac_unit = n_frac / n_frac_norm

    origin = np.asarray(cell_origin_fractional, dtype=float).reshape(3)
    corners = _CUBE_VERTICES_FRAC + origin[None, :]
    signed = (corners - f_anchor[None, :]) @ n_frac_unit
    tol = 1e-9

    intersections: list[np.ndarray] = []
    for u_idx, v_idx in _CUBE_EDGES:
        su, sv = float(signed[u_idx]), float(signed[v_idx])
        if abs(su) <= tol:
            intersections.append(corners[u_idx])
        if abs(sv) <= tol:
            intersections.append(corners[v_idx])
        if (su > tol and sv < -tol) or (su < -tol and sv > tol):
            t_param = su / (su - sv)
            intersections.append(corners[u_idx] + t_param * (corners[v_idx] - corners[u_idx]))

    unique_frac: list[np.ndarray] = []
    for point in intersections:
        if not any(float(np.linalg.norm(point - prev)) <= 1e-7 for prev in unique_frac):
            unique_frac.append(point)

    if len(unique_frac) < 3:
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=int), ()

    vertices_cart = np.asarray(unique_frac, dtype=float) @ lattice
    centroid = np.mean(vertices_cart, axis=0)
    basis_u_tuple, basis_v_tuple = plane_basis_from_normal(n_cart)
    basis_u = np.asarray(basis_u_tuple, dtype=float)
    basis_v = np.asarray(basis_v_tuple, dtype=float)
    rel = vertices_cart - centroid[None, :]
    angles = np.arctan2(rel @ basis_v, rel @ basis_u)
    order = np.argsort(angles, kind="stable")
    vertices_cart = np.ascontiguousarray(vertices_cart[order], dtype=float)

    n_verts = len(vertices_cart)
    faces = np.array([[0, index, index + 1] for index in range(1, n_verts - 1)], dtype=int)
    # Guard against collinear/zero-area degeneracy (e.g. plane intersecting only an edge).
    areas = 0.5 * np.linalg.norm(
        np.cross(
            vertices_cart[faces[:, 1]] - vertices_cart[faces[:, 0]],
            vertices_cart[faces[:, 2]] - vertices_cart[faces[:, 0]],
        ),
        axis=1,
    )
    if float(np.sum(areas)) <= 1e-10:
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=int), ()

    border_segments = tuple(
        (
            (
                float(vertices_cart[index, 0]),
                float(vertices_cart[index, 1]),
                float(vertices_cart[index, 2]),
            ),
            (
                float(vertices_cart[(index + 1) % n_verts, 0]),
                float(vertices_cart[(index + 1) % n_verts, 1]),
                float(vertices_cart[(index + 1) % n_verts, 2]),
            ),
        )
        for index in range(n_verts)
    )
    return vertices_cart, faces, border_segments


def _validate_same_cell_and_composition(lhs: Atoms, rhs: Atoms) -> None:
    if len(lhs) != len(rhs):
        raise EnergyBarrierError(
            "Transition-state structures must contain the same number of atoms."
        )
    if sorted(int(n) for n in lhs.numbers) != sorted(int(n) for n in rhs.numbers):
        raise EnergyBarrierError(
            "Transition-state structures must have matching atomic composition."
        )
    if not np.allclose(lhs.cell.array, rhs.cell.array, atol=1e-8):
        raise EnergyBarrierError("Transition-state structures must share the same simulation cell.")


def _permute_ts_atoms_like_reactant(
    reference_frac: np.ndarray,
    reference_numbers: np.ndarray,
    reference_muon_index: int,
    candidate_frac: np.ndarray,
    candidate_numbers: np.ndarray,
    candidate_muon_index: int,
    cell: np.ndarray,
) -> list[int]:
    """Return index permutation ``order`` mapping ``candidate[order[i]]`` to ``reference[i]``."""

    n_atoms = len(reference_numbers)
    order = [-1] * n_atoms
    order[reference_muon_index] = candidate_muon_index

    ref_groups: dict[int, list[int]] = {}
    cand_groups: dict[int, list[int]] = {}
    for index in range(n_atoms):
        if index != reference_muon_index:
            ref_groups.setdefault(int(reference_numbers[index]), []).append(index)
        if index != candidate_muon_index:
            cand_groups.setdefault(int(candidate_numbers[index]), []).append(index)

    if set(ref_groups) != set(cand_groups):
        raise EnergyBarrierError(
            "Relaxed transition-state host species do not match the reactant host species."
        )
    for atomic_num, ref_indices in ref_groups.items():
        cand_indices = cand_groups[atomic_num]
        if len(ref_indices) != len(cand_indices):
            raise EnergyBarrierError(
                "Relaxed transition-state host atom counts do not match the reactant."
            )
        ref_arr = np.asarray(ref_indices, dtype=int)
        cand_arr = np.asarray(cand_indices, dtype=int)
        costs = nearest_image_distance_matrix(
            reference_frac[ref_arr], candidate_frac[cand_arr], cell
        )
        row_ids, col_ids = linear_sum_assignment(costs)
        for row_id, col_id in zip(row_ids, col_ids, strict=True):
            order[ref_indices[int(row_id)]] = cand_indices[int(col_id)]
    return order


def _align_atom_order_like(reference: Atoms, target: Atoms) -> Atoms:
    """Return a copy of ``target`` reordered to match ``reference`` by species and minimum image."""

    ref_muon_idx = _muon_index(reference)
    tgt_muon_idx = _muon_index(target)
    order = _permute_ts_atoms_like_reactant(
        reference.get_scaled_positions(wrap=True),
        np.asarray(reference.numbers, dtype=int),
        ref_muon_idx,
        target.get_scaled_positions(wrap=True),
        np.asarray(target.numbers, dtype=int),
        tgt_muon_idx,
        np.asarray(reference.cell.array, dtype=float),
    )
    aligned = target.copy()
    aligned.set_scaled_positions(target.get_scaled_positions(wrap=False)[order])
    aligned.set_atomic_numbers(np.asarray(target.numbers, dtype=int)[order])
    orig_frac = target.info.get("mufinder_original_fractional")
    if isinstance(orig_frac, list) and len(orig_frac) == len(order):
        aligned.info["mufinder_original_fractional"] = [orig_frac[index] for index in order]
    labels = target.info.get("mufinder_species_labels")
    if isinstance(labels, list) and len(labels) == len(order):
        aligned.info["mufinder_species_labels"] = [str(labels[index]) for index in order]
    spins = target.info.get("mufinder_atomic_spins")
    if isinstance(spins, list) and len(spins) == len(order):
        reordered_spins = [float(spins[index]) for index in order]
        aligned.info["mufinder_atomic_spins"] = reordered_spins
        aligned.set_initial_magnetic_moments(reordered_spins)
    return aligned


def _seeded_idpp_central_image(
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    fallback_atoms: Atoms,
    muon_index: int,
    *,
    r_frac: np.ndarray,
    p_frac: np.ndarray,
    fallback_frac: np.ndarray,
) -> Atoms:
    images_count = max(5, int(_IDPP_BAND_IMAGES))
    if images_count % 2 == 0:
        images_count += 1
    mid_idx = images_count // 2
    images = [reactant_atoms.copy() for _ in range(images_count)]
    images[-1] = product_atoms.copy()

    # Smoothly interpolate each half-band through the pinned TS seed before IDPP.
    for index in range(images_count):
        if index <= mid_idx:
            alpha = float(index) / float(mid_idx)
            frac_i = (1.0 - alpha) * r_frac + alpha * fallback_frac
        else:
            alpha = float(index - mid_idx) / float(images_count - 1 - mid_idx)
            frac_i = (1.0 - alpha) * fallback_frac + alpha * p_frac
        images[index].set_scaled_positions(frac_i)

    # Pin the central image's muon at ts_fractional before running IDPP.
    images[mid_idx].set_constraint(FixAtoms(indices=[int(muon_index)]))
    neb = NEB(images, method="improvedtangent")
    idpp_interpolate(neb, traj=None, log=None, mic=True)
    central = images[mid_idx].copy()
    central.set_constraint()
    return central


def seeded_intermediate_structure(
    reactant: Structure,
    product: Structure,
    *,
    ts_fractional: Sequence[float] | None = None,
    relaxed_ts_structure: Structure | None = None,
    pristine_structure: Structure | None = None,
    start_fractional: Sequence[float] | None = None,
    end_fractional: Sequence[float] | None = None,
    symprec: float = SYMMETRY_TOLERANCE_ANG,
    site_match_tolerance_ang: float = SITE_IMAGE_MATCH_TOLERANCE_ANG,
    charge_state: str | None = POSITIVE_MUON_CHARGE_STATE,
) -> Structure:
    """Build a NEB intermediate image from a relaxed TS structure or an unrelaxed TS seed.

    - When ``relaxed_ts_structure`` is provided, takes its rigid host drift out (against
      ``pristine_structure``, else against the endpoints' midpoint host), carries it
      onto ``ts_fractional`` via the full space-group operation ``(R, t + m)`` in the
      endpoints' frame (the pristine host moved by ``reactant``'s drift), permutes host atoms into
      ``reactant``'s exact atom order, enforces collinear host and muon spin
      correspondence (aligning a reversal of every spin only where the operations of
      :func:`hop_symmetry_operations` for ``charge_state`` allow one),
      and unwraps every atom by minimum image relative to the prepared endpoints.
    - When ``relaxed_ts_structure`` is ``None`` and ``ts_fractional`` is provided,
      places the central image's muon at ``ts_fractional`` before applying
      ``FixAtoms([muon_index])`` IDPP along the exact unwrapped hop chord, and
      preserves ``ts_fractional`` on the fallback linear-host intermediate if IDPP
      fails or worsens clearance.
    - When both are ``None``, falls back to :func:`idpp_intermediate_structure`.
    """

    if relaxed_ts_structure is None and ts_fractional is None:
        return idpp_intermediate_structure(
            reactant,
            product,
            start_fractional=start_fractional,
            end_fractional=end_fractional,
        )

    reactant_atoms = _structure_to_atoms(reactant, require_muon=True)
    product_atoms = _structure_to_atoms(product, require_muon=True)
    _validate_transition_state_cells(reactant_atoms, product_atoms)
    cell = np.asarray(reactant_atoms.cell.array, dtype=float)
    r_frac, p_frac, muon_index = _unwrapped_endpoint_pair(
        reactant_atoms,
        product_atoms,
        start_fractional=start_fractional,
        end_fractional=end_fractional,
    )
    mid_frac = 0.5 * (r_frac + p_frac)

    if relaxed_ts_structure is not None:
        ts_atoms = _structure_to_atoms(relaxed_ts_structure, require_muon=True)
        _validate_same_cell_and_composition(reactant_atoms, ts_atoms)
        ts_muon_idx = _muon_index(ts_atoms)
        host_mask = np.arange(len(reactant_atoms)) != muon_index

        ts_drift_super = np.zeros(3, dtype=float)
        if host_mask.any():
            if pristine_structure is not None:
                drift_reference = pristine_structure
            else:
                reactant_labels = reactant_atoms.info.get(
                    "mufinder_species_labels", reactant_atoms.get_chemical_symbols()
                )
                drift_reference = Structure(
                    label="endpoint-midpoint-host",
                    lattice_vectors=cell.tolist(),
                    species=[str(reactant_labels[i]) for i in np.flatnonzero(host_mask)],
                    fractional_positions=[list(row) for row in _wrap_unit(mid_frac[host_mask])],
                )
            ts_drift_super = np.asarray(
                rigid_host_drift_median_supercell_fractional(
                    drift_reference, relaxed_ts_structure, error=EnergyBarrierError
                ),
                dtype=float,
            )

        ts_frac = _wrap_unit(ts_atoms.get_scaled_positions(wrap=True) - ts_drift_super)
        ts_muon_wrapped = ts_frac[ts_muon_idx]
        # The pristine host's operations act on the drift-free saddle; its images are put
        # in the endpoints' frame. Against the midpoint host the saddle is in it already.
        frame_drift = (
            cell_host_drift(pristine_structure, reactant)
            if pristine_structure is not None
            else np.zeros(3, dtype=float)
        )

        target_raw = (
            _wrap_unit(ts_muon_wrapped + frame_drift)
            if ts_fractional is None
            else np.asarray(ts_fractional, dtype=float).reshape(3)
        )
        if not np.all(np.isfinite(target_raw)):
            raise EnergyBarrierError("ts_fractional must contain finite coordinates.")
        if _is_explicit_periodic_image(target_raw):
            target_unwrapped = target_raw
        else:
            target_unwrapped = mid_frac[muon_index] + np.asarray(
                nearest_image_delta(target_raw, mid_frac[muon_index], cell), dtype=float
            )

        if pristine_structure is not None:
            pristine_supercell = _pristine_supercell(pristine_structure, reactant_atoms)
            symmetry = _hop_symmetry(pristine_supercell, symprec=symprec, charge_state=charge_state)
            if symmetry is None:
                raise EnergyBarrierError(
                    "Could not determine host symmetry to align the relaxed transition state."
                )
            operations = symmetry.operations
        else:
            operations = (
                np.eye(3, dtype=float)[None, :, :],
                np.zeros((1, 3), dtype=float),
            )

        # The structures' own spins, the muon's included, may be reversed together only
        # for a charge state whose operations may reverse spins; muonium's never are.
        reversal_allowed = (
            spin_policy_for_charge_state(charge_state) is not SpinSymmetryPolicy.KEEP_SPINS
        )
        r_spins = reactant_atoms.info.get("mufinder_atomic_spins")
        ts_spins = ts_atoms.info.get("mufinder_atomic_spins")
        r_spins_arr = (
            np.asarray(r_spins, dtype=float)
            if isinstance(r_spins, list) and len(r_spins) == len(reactant_atoms)
            else None
        )
        ts_spins_arr = (
            np.asarray(ts_spins, dtype=float)
            if isinstance(ts_spins, list) and len(ts_spins) == len(ts_atoms)
            else None
        )

        best_score: tuple[float, float] | None = None
        best_unwrapped: np.ndarray | None = None
        best_spins: list[float] | None = None
        geometrically_matched = False

        for rotation, translation in zip(*operations, strict=True):
            rot = np.asarray(rotation, dtype=float)
            trans = np.asarray(translation, dtype=float)
            img_muon = rot @ ts_muon_wrapped + trans + frame_drift
            delta_mu = np.asarray(
                nearest_image_delta(img_muon, target_unwrapped, cell), dtype=float
            )
            muon_dist = float(np.linalg.norm(delta_mu @ cell))
            if muon_dist > float(site_match_tolerance_ang):
                continue
            geometrically_matched = True
            shift_m = np.rint(target_unwrapped + delta_mu - img_muon)
            total_translation = trans + frame_drift + shift_m
            transformed_frac = ts_frac @ rot.T + total_translation

            order = _permute_ts_atoms_like_reactant(
                mid_frac,
                np.asarray(reactant_atoms.numbers, dtype=int),
                muon_index,
                transformed_frac,
                np.asarray(ts_atoms.numbers, dtype=int),
                ts_muon_idx,
                cell,
            )
            permuted_frac = transformed_frac[order]

            aligned_spins: list[float] | None
            if r_spins_arr is not None and ts_spins_arr is not None:
                perm_ts_spins = ts_spins_arr[order]
                r_host_spins = r_spins_arr[host_mask]
                ts_host_spins = perm_ts_spins[host_mask]
                has_magnetic_host = host_mask.any() and (
                    has_nonzero_spins(r_host_spins.tolist())
                    or has_nonzero_spins(ts_host_spins.tolist())
                )
                host_spin_atol = (
                    max(
                        1e-6,
                        SPIN_MATCH_RELATIVE_TOLERANCE
                        * max(
                            float(np.max(np.abs(r_host_spins))),
                            float(np.max(np.abs(ts_host_spins))),
                        ),
                    )
                    if has_magnetic_host
                    else 1e-6
                )
                r_muon_spin = float(r_spins_arr[muon_index])
                ts_muon_spin = float(perm_ts_spins[muon_index])
                has_muon_spin = abs(r_muon_spin) > 1e-12 or abs(ts_muon_spin) > 1e-12
                muon_spin_atol = (
                    max(
                        1e-6,
                        SPIN_MATCH_RELATIVE_TOLERANCE * max(abs(r_muon_spin), abs(ts_muon_spin)),
                    )
                    if has_muon_spin
                    else 1e-6
                )
                host_ok_pos = (not has_magnetic_host) or bool(
                    np.allclose(ts_host_spins, r_host_spins, rtol=0.0, atol=host_spin_atol)
                )
                muon_ok_pos = (not has_muon_spin) or (
                    abs(ts_muon_spin - r_muon_spin) <= muon_spin_atol
                )
                host_ok_neg = reversal_allowed and (
                    (not has_magnetic_host)
                    or bool(
                        np.allclose(ts_host_spins, -r_host_spins, rtol=0.0, atol=host_spin_atol)
                    )
                )
                muon_ok_neg = reversal_allowed and (
                    (not has_muon_spin) or (abs(-ts_muon_spin - r_muon_spin) <= muon_spin_atol)
                )
                if host_ok_pos and muon_ok_pos:
                    aligned_spins = [float(v) for v in perm_ts_spins.tolist()]
                elif host_ok_neg and muon_ok_neg:
                    aligned_spins = [float(-v) for v in perm_ts_spins.tolist()]
                else:
                    continue
            elif r_spins_arr is not None:
                aligned_spins = [float(v) for v in r_spins_arr.tolist()]
            elif ts_spins_arr is not None:
                aligned_spins = [float(v) for v in ts_spins_arr[order].tolist()]
            else:
                aligned_spins = None

            unwrapped_frac = mid_frac + nearest_image_deltas(mid_frac, permuted_frac, cell)
            unwrapped_frac[muon_index] = permuted_frac[muon_index]
            host_diffs = (unwrapped_frac[host_mask] - mid_frac[host_mask]) @ cell
            host_rms = (
                float(np.sqrt(np.mean(np.sum(host_diffs**2, axis=1)))) if host_mask.any() else 0.0
            )
            score = (round(host_rms, 9), round(muon_dist, 9))
            if best_score is None or score < best_score:
                best_score = score
                best_unwrapped = unwrapped_frac
                best_spins = aligned_spins

        if best_unwrapped is None:
            if geometrically_matched:
                raise EnergyBarrierError(
                    "Relaxed transition-state spin order is incompatible with the prepared endpoints."
                )
            raise EnergyBarrierError(
                "Relaxed transition-state muon position is not symmetry-equivalent to ts_fractional."
            )

        result_atoms = reactant_atoms.copy()
        result_atoms.set_scaled_positions(best_unwrapped)
        if best_spins is not None:
            result_atoms.info["mufinder_atomic_spins"] = best_spins
        return _atoms_to_structure(
            result_atoms,
            template=reactant,
            origin="energy_barriers_neb_intermediate",
            wrap=False,
        )

    # Unrelaxed TS seed: place muon at ts_fractional, run FixAtoms([muon_index]) IDPP,
    # and preserve ts_fractional on any fallback.
    assert ts_fractional is not None
    ts_raw = np.asarray(ts_fractional, dtype=float).reshape(3)
    if not np.all(np.isfinite(ts_raw)):
        raise EnergyBarrierError("ts_fractional must contain finite coordinates.")
    if _is_explicit_periodic_image(ts_raw):
        ts_muon_unwrapped = ts_raw
    else:
        ts_muon_unwrapped = mid_frac[muon_index] + np.asarray(
            nearest_image_delta(ts_raw, mid_frac[muon_index], cell), dtype=float
        )
    fallback_frac = mid_frac.copy()
    fallback_frac[muon_index] = ts_muon_unwrapped
    fallback_atoms = reactant_atoms.copy()
    fallback_atoms.set_scaled_positions(fallback_frac)
    fallback_clearance = _muon_host_clearance(fallback_atoms)

    central = fallback_atoms
    try:
        idpp = _seeded_idpp_central_image(
            reactant_atoms,
            product_atoms,
            fallback_atoms,
            muon_index,
            r_frac=r_frac,
            p_frac=p_frac,
            fallback_frac=fallback_frac,
        )
        idpp_clearance = _muon_host_clearance(idpp)
        if idpp_clearance + _IDPP_CLEARANCE_MARGIN_ANG >= fallback_clearance:
            unwrapped_idpp = mid_frac + nearest_image_deltas(
                mid_frac, idpp.get_scaled_positions(wrap=False), cell
            )
            unwrapped_idpp[muon_index] = ts_muon_unwrapped
            idpp.set_scaled_positions(unwrapped_idpp)
            central = idpp
        else:
            _LOGGER.warning(
                "Pinned-muon IDPP intermediate for %r reduced the muon-host clearance "
                "(%.3f < %.3f A); using the linear-host intermediate with the seeded muon instead.",
                reactant.label,
                idpp_clearance,
                fallback_clearance,
            )
    except Exception:  # noqa: BLE001 - seeding is a heuristic; never block job generation
        _LOGGER.warning(
            "Pinned-muon IDPP seeding failed for %r; falling back to the linear-host intermediate with the seeded muon.",
            reactant.label,
            exc_info=True,
        )
        central = fallback_atoms

    return _atoms_to_structure(
        central,
        template=reactant,
        origin="energy_barriers_neb_intermediate",
        wrap=False,
    )


def _real_mode_vector(vector: Sequence[float] | Sequence[complex] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vector)
    if arr.shape != (3,):
        raise EnergyBarrierError("Mode vectors must contain exactly three Cartesian components.")
    if np.iscomplexobj(arr):
        if not np.all(np.isfinite(arr)):
            raise EnergyBarrierError("Mode vector components must be finite.")
        pivot = int(np.argmax(np.abs(arr)))
        pivot_val = complex(arr[pivot])
        phase = np.exp(-1j * np.angle(pivot_val)) if abs(pivot_val) > 0.0 else 1.0 + 0.0j
        aligned = arr * phase
        norm = float(np.linalg.norm(aligned))
        if norm > 0.0 and float(np.max(np.abs(np.imag(aligned)))) > 1e-6 * norm:
            raise EnergyBarrierError("Mode vector is not real up to a global phase.")
        real = np.real(aligned).astype(float)
    else:
        real = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(real)):
        raise EnergyBarrierError("Mode vector components must be finite.")
    return real


def imaginary_mode_tangent_angle_deg(
    mode_vector_cartesian: Sequence[float] | Sequence[complex] | np.ndarray,
    hop_tangent_cartesian: Sequence[float] | np.ndarray,
) -> float:
    """Return the acute angle in ``[0, 90]`` degrees between an imaginary mode and the hop chord."""

    mode = _real_mode_vector(mode_vector_cartesian)
    tangent = np.asarray(hop_tangent_cartesian, dtype=float).reshape(-1)
    if tangent.shape != (3,) or not np.all(np.isfinite(tangent)):
        raise EnergyBarrierError("Hop tangent must be a finite 3-vector.")
    mode_norm = float(np.linalg.norm(mode))
    tangent_norm = float(np.linalg.norm(tangent))
    if mode_norm <= 1e-12 or tangent_norm <= 1e-12:
        raise EnergyBarrierError("Mode vector and hop tangent must have non-zero length.")
    cosine = abs(float(np.dot(mode, tangent))) / (mode_norm * tangent_norm)
    return float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))


def _group_degenerate_modes(
    vectors: np.ndarray,
    eigenvalues: Sequence[float] | None,
    *,
    eigenvalue_tolerance: float,
    degeneracy_rtol: float,
    degeneracy_atol: float,
) -> list[np.ndarray]:
    if eigenvalues is None:
        return [vectors]
    evals = np.asarray(eigenvalues, dtype=float).reshape(-1)
    if len(evals) != len(vectors):
        raise EnergyBarrierError(
            "mode_eigenvalues must have the same length as mode_vectors_cartesian."
        )
    if not np.all(np.isfinite(evals)):
        raise EnergyBarrierError("mode_eigenvalues must be finite.")
    unstable = np.flatnonzero(evals < -float(eigenvalue_tolerance))
    if unstable.size == 0:
        return []
    ordered = unstable[np.argsort(evals[unstable], kind="stable")]
    blocks: list[list[int]] = []
    for idx in ordered:
        val = float(evals[int(idx)])
        if not blocks:
            blocks.append([int(idx)])
            continue
        ref_val = float(evals[blocks[-1][0]])
        tol = max(float(degeneracy_atol), float(degeneracy_rtol) * max(abs(ref_val), abs(val)))
        if abs(val - ref_val) <= tol:
            blocks[-1].append(int(idx))
        else:
            blocks.append([int(idx)])
    return [vectors[block] for block in blocks]


def transverse_imaginary_nudge_direction(
    mode_vectors_cartesian: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    hop_tangent_cartesian: Sequence[float] | np.ndarray,
    *,
    mode_eigenvalues: Sequence[float] | None = None,
    preferred_direction_cartesian: Sequence[float] | None = None,
    min_transverse_angle_deg: float = 15.0,
    eigenvalue_tolerance: float = 1e-6,
    degeneracy_rtol: float = 1e-3,
    degeneracy_atol: float = 1e-4,
) -> np.ndarray:
    """Return a basis-independent unit Cartesian direction for nudging off a transverse ridge.

    When ``>= 2`` unstable imaginary modes are degenerate, the nudge is obtained
    by projecting a geometry-defined hop-chord-orthogonal direction onto the
    most-transverse eigenspace of the unstable subspace projector ``Q Q^T``, so
    arbitrary orthogonal rotations, sign flips, or reorderings of degenerate
    eigenvectors yield the exact same unit nudge vector.
    """

    raw = np.asarray(mode_vectors_cartesian)
    if raw.ndim == 1 and raw.shape == (3,):
        vectors = _real_mode_vector(raw).reshape(1, 3)
    elif raw.ndim == 2 and raw.shape[1] == 3 and len(raw) >= 1:
        vectors = np.vstack([_real_mode_vector(row) for row in raw])
    else:
        raise EnergyBarrierError(
            "mode_vectors_cartesian must have shape (3,) or (N, 3) with at least one mode."
        )

    tangent = np.asarray(hop_tangent_cartesian, dtype=float).reshape(-1)
    if tangent.shape != (3,) or not np.all(np.isfinite(tangent)):
        raise EnergyBarrierError("Hop tangent must be a finite 3-vector.")
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm <= 1e-12:
        raise EnergyBarrierError("Hop tangent must have non-zero length.")
    t_hat = tangent / tangent_norm
    p_perp = np.eye(3, dtype=float) - np.outer(t_hat, t_hat)
    min_sin = float(np.sin(np.radians(float(min_transverse_angle_deg))))

    # Deterministic hop-chord-orthogonal trial directions independent of eigenvector basis.
    trials: list[np.ndarray] = []
    if preferred_direction_cartesian is not None:
        pref = np.asarray(preferred_direction_cartesian, dtype=float).reshape(-1)
        if pref.shape != (3,) or not np.all(np.isfinite(pref)):
            raise EnergyBarrierError("preferred_direction_cartesian must be a finite 3-vector.")
        pref_perp = p_perp @ pref
        pref_norm = float(np.linalg.norm(pref_perp))
        if pref_norm > 1e-12:
            trials.append(pref_perp / pref_norm)
    basis_u, basis_v = plane_basis_from_normal(t_hat)
    trials.append(np.asarray(basis_u, dtype=float))
    trials.append(np.asarray(basis_v, dtype=float))

    blocks = _group_degenerate_modes(
        vectors,
        mode_eigenvalues,
        eigenvalue_tolerance=eigenvalue_tolerance,
        degeneracy_rtol=degeneracy_rtol,
        degeneracy_atol=degeneracy_atol,
    )

    for block in blocks:
        # Build orthonormal basis Q (3, k) for this unstable subspace W.
        _u, singular_values, vh = np.linalg.svd(block, full_matrices=False)
        if singular_values.size == 0 or float(singular_values[0]) <= 1e-12:
            continue
        rank = int(np.count_nonzero(singular_values > 1e-10 * float(singular_values[0])))
        if rank == 0:
            continue
        q_basis = vh[:rank, :].T  # shape (3, rank), columns orthonormal
        p_w = q_basis @ q_basis.T  # basis-independent projector onto W

        # Basis-independent operator M = P_W P_perp P_W restricted to W:
        # eigenvalues are sin^2(theta) in [0, 1] for unit vectors in W.
        m_sub = q_basis.T @ p_perp @ q_basis
        eigvals, eigvecs = np.linalg.eigh(m_sub)
        max_sin2 = float(eigvals[-1])
        if max_sin2 <= 0.0 or float(np.sqrt(max(0.0, max_sin2))) < min_sin - 1e-12:
            continue

        top_mask = eigvals >= max_sin2 - 1e-6
        q_top = q_basis @ eigvecs[:, top_mask]
        p_top = q_top @ q_top.T  # basis-independent projector onto W_max

        for trial in trials:
            projected = p_top @ trial
            proj_norm = float(np.linalg.norm(projected))
            if proj_norm > 1e-9:
                return projected / proj_norm

        # Fallback: project onto full subspace W if trials somehow missed W_max.
        for trial in trials:
            projected = p_w @ trial
            proj_norm = float(np.linalg.norm(projected))
            if proj_norm > 1e-9:
                return projected / proj_norm

    raise EnergyBarrierError("No transverse imaginary mode was found to nudge along.")


def nudge_along_transverse_imaginary_mode(
    structure: Structure,
    mode_vectors_cartesian: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    hop_tangent_cartesian: Sequence[float] | np.ndarray,
    *,
    step_ang: float = 0.1,
    direction_sign: int = 1,
    mode_eigenvalues: Sequence[float] | None = None,
    preferred_direction_cartesian: Sequence[float] | None = None,
    min_transverse_angle_deg: float = 15.0,
    eigenvalue_tolerance: float = 1e-6,
    degeneracy_rtol: float = 1e-3,
    degeneracy_atol: float = 1e-4,
) -> Structure:
    """Return a copy of ``structure`` with its muon nudged along a transverse imaginary mode.

    Uses :func:`transverse_imaginary_nudge_direction` so degenerate imaginary
    subspaces yield identical nudges under arbitrary orthogonal basis rotations.
    """

    step = float(step_ang)
    if not np.isfinite(step) or step <= 0.0:
        raise EnergyBarrierError("step_ang must be a positive finite distance in Angstrom.")
    if int(direction_sign) not in (-1, 1):
        raise EnergyBarrierError("direction_sign must be +1 or -1.")

    atoms = _structure_to_atoms(structure, require_muon=True)
    muon_index = _muon_index(atoms)
    lattice = lattice_matrix(structure.lattice_vectors, error=EnergyBarrierError)
    direction = transverse_imaginary_nudge_direction(
        mode_vectors_cartesian,
        hop_tangent_cartesian,
        mode_eigenvalues=mode_eigenvalues,
        preferred_direction_cartesian=preferred_direction_cartesian,
        min_transverse_angle_deg=min_transverse_angle_deg,
        eigenvalue_tolerance=eigenvalue_tolerance,
        degeneracy_rtol=degeneracy_rtol,
        degeneracy_atol=degeneracy_atol,
    )
    delta_cart = float(direction_sign) * step * direction
    delta_frac = cartesian_to_fractional(delta_cart, lattice, error=EnergyBarrierError)

    new_positions = [list(row) for row in structure.fractional_positions]
    current = np.asarray(new_positions[muon_index], dtype=float)
    updated = current + delta_frac
    new_positions[muon_index] = [float(updated[0]), float(updated[1]), float(updated[2])]

    return Structure(
        label=structure.label,
        origin=structure.origin,
        lattice_vectors=[list(row) for row in structure.lattice_vectors],
        species=list(structure.species),
        fractional_positions=new_positions,
        source_file=structure.source_file,
        parent_structure_id=structure.parent_structure_id,
        properties=copy.deepcopy(dict(structure.properties)),
    )
