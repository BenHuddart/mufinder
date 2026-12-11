"""Adapter from pristine-relaxation UI state into workflow job expansion."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from uuid import UUID

import numpy as np
from scipy.optimize import linear_sum_assignment

from mufinder.app.adapter_common import (
    AdapterExpansion,
    KpointAdjustment,
    claim_unique_name,
    find_keyword_spec,
    inherited_project_cutoff,
    is_identity_supercell,
    kpoint_reference_lattice,
    prepare_row,
    reference_is_supercell_of,
    require_row_label,
    row_values_has_keyword,
    seed_workflow_defaults,
    structure_for_row,
    template_from_values,
)
from mufinder.app.relaxation_types import (
    VALID_MUON_CONSTRAINTS,
    MuonConstraintMode,
    MuonRelaxationConfig,
    MuonRelaxationRow,
    PristineRelaxationConfig,
    SupercellMatrix,
)
from mufinder.castep_io.schema import canonical_keyword_name
from mufinder.castep_io.types import (
    BlockSection,
    KeywordAssignment,
)
from mufinder.domain.charge_states import (
    MUON_RELAXATION_CALC_TYPES,
    MUON_RELAXATION_CHARGES,
    MUON_RELAXATION_JOB_PREFIXES,
    MUONIUM_CHARGE_STATE,
    MUONIUM_MUON_SPIN,
    POSITIVE_MUON_CHARGE_STATE,
    _charge_state_key,
    canonical_charge_state,
    is_muon_relaxation_calc_type,
    muon_charge_for_state,
    muon_charge_state_label,
    muon_charge_state_prefix,
    muon_relaxation_calc_type,
    seed_muon_spins,
)
from mufinder.domain.constants import MUON_MASS_AMU
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.magnetic_properties import (
    collinear_spins_from_structure,
    has_nonzero_spins,
    propagation_vector_from_structure,
)
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.ase_bridge import is_muon_label
from mufinder.science.kpoint_grids import (
    equivalent_grid_for_supercell,
    supercell_lattice_vectors,
)
from mufinder.science.lattice import (
    lattice_frac_to_cart,
    nearest_image_delta,
    nearest_image_distance_matrix,
    wrap_fractional,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    SpglibCell,
    SymmetryOperations,
    species_element_symbol,
    species_to_atomic_numbers,
    symmetry_operations,
)
from mufinder.science.supercell import build_supercell_structure
from mufinder.science.wyckoff_analysis import (
    SymmetryLocus,
    closed_spin_preserving_subgroup,
    filter_spin_preserving_operations,
    project_to_symmetry_locus,
    symmetrize_structure_to_operations,
    wyckoff_label_for_position,
)
from mufinder.workflow._common import constrained_muon_relaxation_constraints_block
from mufinder.workflow.bridge import StructureBridgeError, structure_to_spec
from mufinder.workflow.merge import merge_templates
from mufinder.workflow.relaxation import RelaxationJobConfig, expand_relaxation_jobs
from mufinder.workflow.types import CellTemplate, InputTemplate, JobSpec, ParamTemplate

# These names moved to ``mufinder.domain.charge_states`` (durable persisted
# vocabulary, not presentation detail) and are re-exported here because app-layer
# call sites and tests import them from this module.
__all__ = [
    "FIXED_MUON_CONSTRAINT_NORMALS",
    "MUON_RELAXATION_CALC_TYPES",
    "MUON_RELAXATION_CHARGES",
    "MUON_RELAXATION_JOB_PREFIXES",
    "MUONIUM_CHARGE_STATE",
    "POSITIVE_MUON_CHARGE_STATE",
    "MuonSymmetryLocusPreview",
    "ResolvedMuonConstraint",
    "canonical_charge_state",
    "expand_muon_relaxation_jobs",
    "expand_pristine_relaxation_jobs",
    "is_muon_relaxation_calc_type",
    "muon_charge_for_state",
    "muon_charge_state_label",
    "muon_charge_state_prefix",
    "muon_relaxation_calc_type",
    "preview_muon_symmetry_locus",
    "resolve_muon_row_constraint",
    "spin_polarized_changes_symmetry_locus",
    "suggested_grid_for_row",
]

#: Orthonormal Cartesian normals used when fixing all three muon coordinates.
FIXED_MUON_CONSTRAINT_NORMALS: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)

_LOCUS_DIMENSION_LABELS: dict[int, str] = {
    0: "0D point",
    1: "1D line",
    2: "2D plane",
    3: "General 3D position",
}

_NORMAL_SUBSPACE_TOL = 1e-5
_STABILISER_TOLERANCE_SCALE = 10.0
_SUPERCELL_SYMMETRY_CACHE_MAX = 64
_PREVIEW_LOCUS_CACHE_MAX = 256
_RESOLVED_SYMMETRY_CACHE_MAX = 128

_SUPERCELL_SYMMETRY_CACHE: OrderedDict[
    tuple[str, SupercellMatrix | None],
    tuple[Structure, list[float] | None, SymmetryOperations | None],
] = OrderedDict()
_PREVIEW_LOCUS_CACHE: OrderedDict[
    tuple[str, tuple[float, float, float], SupercellMatrix | None, str, bool],
    MuonSymmetryLocusPreview,
] = OrderedDict()
_RESOLVED_SYMMETRY_CACHE: OrderedDict[
    tuple[
        str,
        str,
        tuple[float, float, float],
        SupercellMatrix | None,
        str,
        bool,
        tuple[tuple[float, float, float], ...],
    ],
    tuple[
        list[list[float]],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[tuple[float, float, float], ...],
        str,
        str,
        int,
    ],
] = OrderedDict()


def _cache_put(cache: OrderedDict, key: object, value: object, *, maxsize: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)


def _host_symmetry_fingerprint(host_structure: Structure) -> str:
    """Return a deterministic content fingerprint of ``host_structure`` for symmetry caching."""

    spins = collinear_spins_from_structure(host_structure)
    prop_vec = propagation_vector_from_structure(host_structure)
    payload = {
        "lattice": [[round(float(v), 8) for v in row] for row in host_structure.lattice_vectors],
        "species": list(host_structure.species),
        "positions": [
            [round(float(v), 8) for v in pos] for pos in host_structure.fractional_positions
        ],
        "spins": ([round(float(s), 6) for s in spins] if spins is not None else None),
        "kvec": [round(float(k), 6) for k in prop_vec],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]


def _canonical_castep_species_key(label: str) -> str:
    """Return a case-insensitive key preserving distinct CASTEP species labels (e.g. ``Fe:A``)."""

    text = str(label).strip()
    if ":" in text:
        head, tail = text.split(":", 1)
        element = species_element_symbol(head)
        prefix = element.casefold() if element is not None else head.strip().casefold()
        return f"{prefix}:{tail.strip().casefold()}"
    element = species_element_symbol(text)
    if element is not None and text.casefold() == element.casefold():
        return element.casefold()
    return text.casefold()


def _has_split_castep_species(species: Sequence[str]) -> bool:
    """Return whether two distinct CASTEP species labels in ``species`` share an element."""

    seen_by_element: dict[str, str] = {}
    for label in species:
        if is_muon_label(label):
            continue
        element = species_element_symbol(label)
        if element is None:
            continue
        key = _canonical_castep_species_key(label)
        previous = seen_by_element.get(element)
        if previous is not None and previous != key:
            return True
        seen_by_element[element] = key
    return False


def _species_distinct_spglib_cell(structure: Structure) -> SpglibCell | None:
    """Build an spglib cell with unique integer type IDs per full CASTEP species label.

    Validates that every species label names a chemical element (returning
    ``None`` for unrecognised labels) while keeping distinct CASTEP species
    such as ``Fe:A`` and ``Fe:B`` inequivalent in symmetry detection.
    """

    if len(structure.species) != len(structure.fractional_positions):
        return None
    if species_to_atomic_numbers(structure.species) is None:
        return None
    type_ids: dict[str, int] = {}
    numbers: list[int] = []
    for label in structure.species:
        key = _canonical_castep_species_key(label)
        type_id = type_ids.get(key)
        if type_id is None:
            type_id = len(type_ids) + 1
            type_ids[key] = type_id
        numbers.append(type_id)
    return (
        np.asarray(structure.lattice_vectors, dtype=float),
        np.asarray(structure.fractional_positions, dtype=float).reshape(-1, 3),
        np.asarray(numbers, dtype=int),
    )


def _cached_supercell_symmetry(
    host_structure: Structure,
    supercell_matrix: SupercellMatrix | None,
) -> tuple[Structure, list[float] | None, SymmetryOperations | None, str]:
    """Build (or retrieve cached) base supercell, collinear host spins, and spglib operations."""

    normalized_matrix = None if is_identity_supercell(supercell_matrix) else supercell_matrix
    host_fp = _host_symmetry_fingerprint(host_structure)
    cache_key = (host_fp, normalized_matrix)
    cached = _SUPERCELL_SYMMETRY_CACHE.get(cache_key)
    if cached is not None:
        _SUPERCELL_SYMMETRY_CACHE.move_to_end(cache_key)
        base, host_spins, crystal_ops = cached
        return base, (list(host_spins) if host_spins is not None else None), crystal_ops, host_fp

    base, host_spins = _base_structure_for_muon_row(host_structure, normalized_matrix)
    base_cell = _species_distinct_spglib_cell(base)
    crystal_ops = (
        symmetry_operations(base_cell, symprec=SYMMETRY_TOLERANCE_ANG)
        if base_cell is not None
        else None
    )
    _cache_put(
        _SUPERCELL_SYMMETRY_CACHE,
        cache_key,
        (base, (list(host_spins) if host_spins is not None else None), crystal_ops),
        maxsize=_SUPERCELL_SYMMETRY_CACHE_MAX,
    )
    return base, (list(host_spins) if host_spins is not None else None), crystal_ops, host_fp


@dataclass(frozen=True, slots=True)
class MuonSymmetryLocusPreview:
    """Preview of a muon site's symmetry locus for UI summaries and staging."""

    dimension: int
    constraint_count: int
    locus_summary: str
    is_constrainable: bool
    reason: str = ""
    wyckoff_label: str | None = None
    site_symmetry_symbol: str | None = None
    magnetic_symmetry_lowered: bool = False
    constraint_normals_cartesian: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedMuonConstraint:
    """Resolved constraint state for one muon-relaxation row."""

    mode: MuonConstraintMode
    structure: Structure
    muon_supercell_fractional: tuple[float, float, float]
    muon_host_fractional: tuple[float, float, float]
    constraint_normals_cartesian: tuple[tuple[float, float, float], ...] = ()
    locus_summary: str = ""
    anchor_fingerprint: str | None = None
    workflow_owns_ionic_constraints: bool = False
    locus_dimension: int = 3
    ionic_constraints: BlockSection | None = None
    fix_com: bool | None = None


def _muon_supercell_fractional_position(
    host_fractional_position: tuple[float, float, float],
    matrix: SupercellMatrix | None,
) -> tuple[float, float, float]:
    wrapped = np.mod(np.asarray(host_fractional_position, dtype=float), 1.0)
    if is_identity_supercell(matrix):
        return tuple(float(component) for component in wrapped)  # type: ignore[return-value]
    parsed = np.asarray(matrix, dtype=float)
    supercell_fractional = wrapped @ np.linalg.inv(parsed)
    return tuple(float(component % 1.0) for component in supercell_fractional)  # type: ignore[return-value]


def _fold_supercell_fractional_to_host(
    position: Sequence[float],
    matrix: SupercellMatrix | None,
) -> tuple[float, float, float]:
    host_pos = position if is_identity_supercell(matrix) else lattice_frac_to_cart(position, matrix)
    wrapped = wrap_fractional(host_pos, snap_tolerance=1e-12)
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _base_structure_for_muon_row(
    host_structure: Structure,
    supercell_matrix: SupercellMatrix | None,
) -> tuple[Structure, list[float] | None]:
    """Build the host or supercell base structure while preserving collinear host spins."""

    collinear_host_spins = collinear_spins_from_structure(host_structure)
    raw_host_spins = host_structure.properties.get("atomic_spins")
    effective_host_spins = (
        list(collinear_host_spins)
        if not has_nonzero_spins(raw_host_spins if isinstance(raw_host_spins, list) else None)
        and has_nonzero_spins(collinear_host_spins)
        else (list(raw_host_spins) if isinstance(raw_host_spins, list) else None)
    )
    if is_identity_supercell(supercell_matrix):
        return host_structure, effective_host_spins

    assert supercell_matrix is not None
    if effective_host_spins is not None and has_nonzero_spins(effective_host_spins):
        base, expanded_spins = build_supercell_structure(
            host_structure,
            supercell_matrix,
            atomic_spins=effective_host_spins,
            propagation_vector=propagation_vector_from_structure(host_structure),
        )
        return base, expanded_spins

    base, _ = build_supercell_structure(
        host_structure,
        supercell_matrix,
        atomic_spins=raw_host_spins if isinstance(raw_host_spins, list) else None,
        propagation_vector=propagation_vector_from_structure(host_structure),
    )
    raw_spins = base.properties.get("atomic_spins")
    return base, (list(raw_spins) if isinstance(raw_spins, list) else None)


def _build_muon_structure_from_base(
    base: Structure,
    host_spins: list[float] | None,
    *,
    label: str,
    site_id: object,
    initial_fractional_position: tuple[float, float, float],
    charge_state: str,
    supercell_matrix: SupercellMatrix | None,
) -> Structure:
    """Assemble a muonated ``Structure`` from an already-built base supercell."""

    muon_position = _muon_supercell_fractional_position(
        initial_fractional_position, supercell_matrix
    )
    properties = dict(base.properties)
    # Neutral muonium is open-shell: mu+ binds one electron (S = 1/2, ~1 muB). Seed +1 on the
    # muon so the spin-polarised SCF localises the unpaired electron there; the diamagnetic mu+
    # has no bound electron and stays 0.
    canonical_charge = _charge_state_key(charge_state)
    is_muonium = canonical_charge == MUONIUM_CHARGE_STATE
    muon_spin = MUONIUM_MUON_SPIN if is_muonium else 0.0
    # The muon is appended as the last atom (see below), so seed it there. Only materialise the
    # array when it carries information: a magnetic host (host_spins) or a muonium seed. A
    # diamagnetic muon on a non-magnetic host needs no spin array at all.
    if host_spins or is_muonium:
        atom_count = len(base.fractional_positions) + 1
        properties["atomic_spins"] = seed_muon_spins(
            host_spins or None,
            atom_count=atom_count,
            muon_indices=(atom_count - 1,),
            muon_spin=muon_spin,
        )

    return Structure(
        label=f"{base.label}_{muon_charge_state_prefix(canonical_charge)}_{label}",
        origin=base.origin,
        lattice_vectors=[list(vector) for vector in base.lattice_vectors],
        species=list(base.species) + ["H:mu"],
        fractional_positions=[list(position) for position in base.fractional_positions]
        + [list(muon_position)],
        source_file=base.source_file,
        parent_structure_id=base.parent_structure_id,
        properties={
            **properties,
            "muon_site_id": str(site_id),
            "muon_charge_state": canonical_charge,
            "muon_initial_fractional_position_host": [
                float(value) for value in initial_fractional_position
            ],
            "muon_initial_fractional_position_supercell": [float(value) for value in muon_position],
        },
    )


def _build_muon_structure(
    host_structure: Structure,
    *,
    label: str,
    site_id: object,
    initial_fractional_position: tuple[float, float, float],
    charge_state: str,
    supercell_matrix: SupercellMatrix | None,
) -> tuple[Structure, Structure]:
    """Return ``(base_supercell, muon_structure)`` with ``H:mu`` appended last."""

    base, host_spins = _base_structure_for_muon_row(host_structure, supercell_matrix)
    muon_structure = _build_muon_structure_from_base(
        base,
        host_spins,
        label=label,
        site_id=site_id,
        initial_fractional_position=initial_fractional_position,
        charge_state=charge_state,
        supercell_matrix=supercell_matrix,
    )
    return base, muon_structure


def _pair_seed_host_ions_to_base(
    seed_host_positions: np.ndarray,
    seed_host_keys: Sequence[str],
    base_positions: np.ndarray,
    base_keys: Sequence[str],
    base_lattice: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """Return ``(seed_for_base, shift_super)`` pairing seed host ions onto ``base`` in supercell frame.

    Uses rare-species trial shifts (identical in spirit to ``_pair_host_only``)
    and per-species Hungarian assignment so species-grouped CASTEP ``.ts`` or
    ``-out.cell`` structures with arbitrary rigid host drift map 1-to-1 onto
    ``base``'s canonical atom order and origin.
    """

    n_host = len(base_keys)
    base_by_key: dict[str, list[int]] = {}
    seed_by_key: dict[str, list[int]] = {}
    for idx, key in enumerate(base_keys):
        base_by_key.setdefault(key, []).append(idx)
    for idx, key in enumerate(seed_host_keys):
        seed_by_key.setdefault(key, []).append(idx)

    rare_key = min(base_by_key, key=lambda key: len(base_by_key[key]))
    ref_seed = seed_by_key[rare_key][0]
    trial_shifts: list[np.ndarray] = [np.zeros(3, dtype=float)]
    for base_idx in base_by_key[rare_key]:
        candidate = np.asarray(
            nearest_image_delta(
                seed_host_positions[ref_seed], base_positions[base_idx], base_lattice
            ),
            dtype=float,
        )
        if not any(np.allclose(candidate, existing, atol=1e-9) for existing in trial_shifts):
            trial_shifts.append(candidate)

    zero = np.zeros(3, dtype=float)
    trials: list[tuple[float, float, list[int], np.ndarray]] = []
    for tau in trial_shifts:
        shift = tau.copy()
        seed_for_base = [0] * n_host
        for _ in range(3):
            for key, b_indices in base_by_key.items():
                s_indices = seed_by_key[key]
                b_arr = np.asarray(b_indices, dtype=int)
                s_arr = np.asarray(s_indices, dtype=int)
                if len(b_indices) == 1:
                    seed_for_base[b_indices[0]] = s_indices[0]
                    continue
                costs = nearest_image_distance_matrix(
                    seed_host_positions[s_arr] - shift, base_positions[b_arr], base_lattice
                )
                row_ids, col_ids = linear_sum_assignment(costs)
                for row_id, col_id in zip(row_ids, col_ids, strict=True):
                    seed_for_base[b_indices[int(col_id)]] = s_indices[int(row_id)]
            deltas = np.asarray(
                [
                    nearest_image_delta(
                        seed_host_positions[seed_for_base[b_idx]] - shift,
                        base_positions[b_idx],
                        base_lattice,
                    )
                    for b_idx in range(n_host)
                ],
                dtype=float,
            )
            shift = np.asarray(
                nearest_image_delta(shift + np.mean(deltas, axis=0), zero, base_lattice),
                dtype=float,
            )
        final_deltas = np.asarray(
            [
                nearest_image_delta(
                    seed_host_positions[seed_for_base[b_idx]] - shift,
                    base_positions[b_idx],
                    base_lattice,
                )
                for b_idx in range(n_host)
            ],
            dtype=float,
        )
        rms_ang = float(np.sqrt(np.mean(np.sum((final_deltas @ base_lattice) ** 2, axis=1))))
        shift_norm_ang = float(np.linalg.norm(shift @ base_lattice))
        trials.append((rms_ang, shift_norm_ang, list(seed_for_base), shift))

    min_rms = min(item[0] for item in trials)
    best = min(
        (item for item in trials if item[0] <= min_rms + 1e-3),
        key=lambda item: (item[1], item[0]),
    )
    return best[2], best[3]


def _muon_structure_from_seed(
    seed_structure: Structure,
    base: Structure,
    host_spins: list[float] | None,
    *,
    label: str,
    site_id: object,
    initial_fractional_position: tuple[float, float, float],
    charge_state: str,
) -> Structure | None:
    """Normalise a pre-built muonated seed supercell for ``row``, or ``None`` if incompatible.

    Verifies per-species host composition against ``base``, geometrically pairs
    host ions onto ``base``'s canonical atom order (preventing spin scrambling
    on species-grouped CASTEP ``.ts`` / ``-out.cell`` seeds), and removes any
    unweighted rigid host-centroid shift so the structure aligns with ``base``'s
    symmetry operations while preserving every internal bond vector.
    """

    if len(seed_structure.species) != len(seed_structure.fractional_positions):
        return None
    seed_lat = np.asarray(seed_structure.lattice_vectors, dtype=float)
    base_lat = np.asarray(base.lattice_vectors, dtype=float)
    if seed_lat.shape != (3, 3) or base_lat.shape != (3, 3):
        return None
    if not np.allclose(seed_lat, base_lat, atol=1e-3):
        return None
    muon_indices = [idx for idx, sp in enumerate(seed_structure.species) if is_muon_label(sp)]
    if len(muon_indices) != 1:
        return None
    muon_idx = muon_indices[0]
    host_indices = [idx for idx in range(len(seed_structure.species)) if idx != muon_idx]
    if not host_indices or len(host_indices) != len(base.fractional_positions):
        return None

    seed_host_keys = [
        _canonical_castep_species_key(seed_structure.species[idx]) for idx in host_indices
    ]
    base_keys = [_canonical_castep_species_key(sp) for sp in base.species]
    if Counter(seed_host_keys) != Counter(base_keys):
        return None

    seed_host_positions = np.asarray(
        [seed_structure.fractional_positions[idx] for idx in host_indices], dtype=float
    ).reshape(-1, 3)
    base_positions = np.asarray(base.fractional_positions, dtype=float).reshape(-1, 3)
    seed_for_base, shift_super = _pair_seed_host_ions_to_base(
        seed_host_positions,
        seed_host_keys,
        base_positions,
        base_keys,
        base_lat,
    )

    ordered_species = [str(sp) for sp in base.species] + ["H:mu"]
    ordered_positions: list[list[float]] = []
    for b_idx in range(len(base.species)):
        s_local = seed_for_base[b_idx]
        aligned = wrap_fractional(seed_host_positions[s_local] - shift_super, snap_tolerance=1e-12)
        ordered_positions.append([float(aligned[0]), float(aligned[1]), float(aligned[2])])
    seed_muon_pos = np.asarray(seed_structure.fractional_positions[muon_idx], dtype=float).reshape(
        3
    )
    aligned_muon = wrap_fractional(seed_muon_pos - shift_super, snap_tolerance=1e-12)
    muon_position = (float(aligned_muon[0]), float(aligned_muon[1]), float(aligned_muon[2]))
    ordered_positions.append([muon_position[0], muon_position[1], muon_position[2]])

    canonical_charge = _charge_state_key(charge_state)
    is_muonium = canonical_charge == MUONIUM_CHARGE_STATE
    muon_spin = MUONIUM_MUON_SPIN if is_muonium else 0.0

    properties = dict(base.properties)
    properties.pop("atomic_spins", None)
    properties.pop("initial_magnetic_moments", None)
    seed_spins = collinear_spins_from_structure(seed_structure)
    effective_host_spins: list[float] | None = None
    if seed_spins is not None and len(seed_spins) == len(seed_structure.species):
        mapped_seed_spins = [
            float(seed_spins[host_indices[seed_for_base[b_idx]]])
            for b_idx in range(len(base.species))
        ]
        if has_nonzero_spins(mapped_seed_spins):
            effective_host_spins = mapped_seed_spins
    if effective_host_spins is None and host_spins and has_nonzero_spins(host_spins):
        effective_host_spins = list(host_spins)
    if effective_host_spins or is_muonium:
        atom_count = len(ordered_positions)
        properties["atomic_spins"] = seed_muon_spins(
            effective_host_spins or None,
            atom_count=atom_count,
            muon_indices=(atom_count - 1,),
            muon_spin=muon_spin,
        )

    return Structure(
        label=f"{base.label}_{muon_charge_state_prefix(canonical_charge)}_{label}",
        origin=seed_structure.origin,
        lattice_vectors=[list(vector) for vector in seed_structure.lattice_vectors],
        species=ordered_species,
        fractional_positions=ordered_positions,
        source_file=seed_structure.source_file or base.source_file,
        parent_structure_id=seed_structure.parent_structure_id or base.parent_structure_id,
        properties={
            **properties,
            "muon_site_id": str(site_id),
            "muon_charge_state": canonical_charge,
            "muon_seed_structure_id": str(seed_structure.id),
            "muon_initial_fractional_position_host": [
                float(value) for value in initial_fractional_position
            ],
            "muon_initial_fractional_position_supercell": [float(value) for value in muon_position],
        },
    )


def _structure_for_muon_row(
    host_structure: Structure,
    row: MuonRelaxationRow,
    *,
    seed_structure: Structure | None = None,
) -> Structure:
    base, host_spins = _base_structure_for_muon_row(host_structure, row.supercell_matrix)
    if seed_structure is not None:
        from_seed = _muon_structure_from_seed(
            seed_structure,
            base,
            host_spins,
            label=row.label,
            site_id=row.site_id,
            initial_fractional_position=row.initial_fractional_position,
            charge_state=row.charge_state,
        )
        if from_seed is not None:
            return from_seed
    return _build_muon_structure_from_base(
        base,
        host_spins,
        label=row.label,
        site_id=row.site_id,
        initial_fractional_position=row.initial_fractional_position,
        charge_state=row.charge_state,
        supercell_matrix=row.supercell_matrix,
    )


def _spin_polarized_disabled(parameter_values: Mapping[str, object]) -> bool:
    for raw_name, raw_value in parameter_values.items():
        spec = find_keyword_spec(raw_name)
        if spec is not None and canonical_keyword_name(spec.file, spec.name) == "spin_polarized":
            return raw_value is False
    return False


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


def _normals_as_tuples(normals: np.ndarray) -> tuple[tuple[float, float, float], ...]:
    arr = np.asarray(normals, dtype=float).reshape(-1, 3)
    return tuple(
        (
            0.0 if float(row[0]) == 0.0 else float(row[0]),
            0.0 if float(row[1]) == 0.0 else float(row[1]),
            0.0 if float(row[2]) == 0.0 else float(row[2]),
        )
        for row in arr
    )


def _same_normal_subspace(
    stored_normals: Sequence[Sequence[float]],
    resolved_normals: Sequence[Sequence[float]],
    *,
    tol: float = _NORMAL_SUBSPACE_TOL,
) -> bool:
    if len(stored_normals) != len(resolved_normals) or not stored_normals:
        return False
    q_stored = np.asarray(stored_normals, dtype=float).reshape(-1, 3)
    q_resolved = np.asarray(resolved_normals, dtype=float).reshape(-1, 3)
    if not (np.all(np.isfinite(q_stored)) and np.all(np.isfinite(q_resolved))):
        return False
    gram = q_stored @ q_stored.T
    if float(np.max(np.abs(gram - np.eye(len(stored_normals))))) > tol:
        return False
    p_stored = q_stored.T @ q_stored
    p_resolved = q_resolved.T @ q_resolved
    return float(np.max(np.abs(p_stored - p_resolved))) <= tol


def _constraint_anchor_fingerprint(
    structure: Structure,
    *,
    mode: MuonConstraintMode,
    normals: Sequence[Sequence[float]],
) -> str:
    spins = collinear_spins_from_structure(structure)
    payload = {
        "mode": mode,
        "lattice": [[round(float(v), 8) for v in row] for row in structure.lattice_vectors],
        "species": list(structure.species),
        "positions": [[round(float(v), 8) for v in pos] for pos in structure.fractional_positions],
        "spins": ([round(float(s), 6) for s in spins] if spins is not None else None),
        "normals": [[round(float(c), 8) for c in vec] for vec in normals],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest[:16]


def _format_symmetry_locus_summary(
    host_structure: Structure,
    muon_host_fractional: tuple[float, float, float],
    *,
    dimension: int,
    magnetic_lowered: bool,
    species_split: bool = False,
) -> tuple[str, str | None, str | None]:
    dim_label = _LOCUS_DIMENSION_LABELS.get(dimension, f"{dimension}D locus")
    constraint_count = max(0, 3 - dimension)
    if dimension >= 3:
        return f"{dim_label} (0 constraints)", None, None

    wyckoff_label: str | None = None
    site_symbol: str | None = None
    if not magnetic_lowered and not species_split:
        match = wyckoff_label_for_position(
            host_structure,
            muon_host_fractional,
            symprec=SYMMETRY_TOLERANCE_ANG,
        )
        if match.matched and match.label:
            wyckoff_label = match.label
            site_symbol = match.site_symmetry_symbol

    constraints_text = plural(constraint_count, "constraint")
    if wyckoff_label:
        wyckoff_part = f"{wyckoff_label} \u00b7 {site_symbol}" if site_symbol else wyckoff_label
        return f"{dim_label} ({wyckoff_part}, {constraints_text})", wyckoff_label, site_symbol
    if magnetic_lowered:
        return f"{dim_label} (magnetic symmetry, {constraints_text})", None, None
    return f"{dim_label} ({constraints_text})", None, None


@dataclass(frozen=True, slots=True)
class _SymmetryAnalysis:
    symmetrized_structure: Structure
    muon_supercell_fractional: tuple[float, float, float]
    muon_host_fractional: tuple[float, float, float]
    locus: SymmetryLocus | None
    crystal_locus: SymmetryLocus | None
    diamagnetic_locus: SymmetryLocus | None
    preserve_muon_spin: bool
    magnetic_lowered: bool
    failure_reason: str = ""


def _analyze_muon_symmetry_locus(
    host_structure: Structure,
    *,
    label: str,
    site_id: object,
    initial_fractional_position: tuple[float, float, float],
    charge_state: str,
    supercell_matrix: SupercellMatrix | None,
    preserve_muon_spin: bool,
    symmetrize: bool = True,
    seed_structure: Structure | None = None,
) -> _SymmetryAnalysis:
    base, host_spins, crystal_ops, _host_fp = _cached_supercell_symmetry(
        host_structure, supercell_matrix
    )
    muon_structure: Structure | None = None
    if seed_structure is not None:
        muon_structure = _muon_structure_from_seed(
            seed_structure,
            base,
            host_spins,
            label=label,
            site_id=site_id,
            initial_fractional_position=initial_fractional_position,
            charge_state=charge_state,
        )
    if muon_structure is None:
        muon_structure = _build_muon_structure_from_base(
            base,
            host_spins,
            label=label,
            site_id=site_id,
            initial_fractional_position=initial_fractional_position,
            charge_state=charge_state,
            supercell_matrix=supercell_matrix,
        )
    muon_super_frac = tuple(float(v) for v in muon_structure.fractional_positions[-1])
    muon_host_frac = _fold_supercell_fractional_to_host(muon_super_frac, supercell_matrix)
    supercell_lattice = np.asarray(base.lattice_vectors, dtype=float)

    if crystal_ops is None:
        return _SymmetryAnalysis(
            symmetrized_structure=muon_structure,
            muon_supercell_fractional=muon_super_frac,
            muon_host_fractional=muon_host_frac,
            locus=None,
            crystal_locus=None,
            diamagnetic_locus=None,
            preserve_muon_spin=preserve_muon_spin,
            magnetic_lowered=False,
            failure_reason=(
                "Could not determine crystal symmetry operations for the host supercell; "
                "choose 'Fix muon position' or 'Free' instead."
            ),
        )

    tolerances = (
        max(float(SYMMETRY_TOLERANCE_ANG) * _STABILISER_TOLERANCE_SCALE, 1e-3),
        float(SYMMETRY_TOLERANCE_ANG),
    )
    muon_struct_spins = collinear_spins_from_structure(muon_structure)
    muon_host_spins = (
        muon_struct_spins[:-1]
        if muon_struct_spins is not None and len(muon_struct_spins) == len(muon_structure.species)
        else None
    )
    has_magnetic_host = has_nonzero_spins(host_spins) or has_nonzero_spins(muon_host_spins)

    symmetrized = muon_structure
    final_locus: SymmetryLocus | None = None
    crystal_locus: SymmetryLocus | None = None
    diamagnetic_locus: SymmetryLocus | None = None

    for stab_tol in tolerances:
        raw_stab_ops = _point_stabiliser_operations(
            muon_super_frac,
            crystal_ops,
            supercell_lattice,
            tolerance_ang=stab_tol,
        )
        point_ops = raw_stab_ops
        candidate_crystal_locus = project_to_symmetry_locus(
            muon_super_frac, point_ops, supercell_lattice
        )
        if candidate_crystal_locus is None:
            point_ops = [
                op
                for op in raw_stab_ops
                if project_to_symmetry_locus(muon_super_frac, [op], supercell_lattice) is not None
            ]
            candidate_crystal_locus = project_to_symmetry_locus(
                muon_super_frac, point_ops, supercell_lattice
            )

        if has_magnetic_host:
            diamagnetic_ops = filter_spin_preserving_operations(
                muon_structure, point_ops, preserve_muon_spin=False
            )
            candidate_diamagnetic_locus = project_to_symmetry_locus(
                muon_super_frac, diamagnetic_ops, supercell_lattice
            )
            if preserve_muon_spin:
                effective_ops = filter_spin_preserving_operations(
                    muon_structure, diamagnetic_ops, preserve_muon_spin=True
                )
                candidate_effective_locus = project_to_symmetry_locus(
                    muon_super_frac, effective_ops, supercell_lattice
                )
            else:
                effective_ops = diamagnetic_ops
                candidate_effective_locus = candidate_diamagnetic_locus
        else:
            effective_ops = tuple(point_ops)
            candidate_diamagnetic_locus = candidate_crystal_locus
            candidate_effective_locus = candidate_crystal_locus

        if candidate_effective_locus is None:
            continue

        if not symmetrize or candidate_effective_locus.dimension >= 3:
            final_locus = candidate_effective_locus
            crystal_locus = candidate_crystal_locus
            diamagnetic_locus = candidate_diamagnetic_locus
            break

        try:
            candidate_symmetrized = symmetrize_structure_to_operations(
                muon_structure,
                effective_ops,
                preserve_muon_spin=preserve_muon_spin,
            )
        except ValueError:
            continue
        sym_muon_pos = tuple(float(v) for v in candidate_symmetrized.fractional_positions[-1])
        surviving_ops = closed_spin_preserving_subgroup(
            candidate_symmetrized,
            effective_ops,
            preserve_muon_spin=preserve_muon_spin,
        )
        resolved_locus = project_to_symmetry_locus(sym_muon_pos, surviving_ops, supercell_lattice)
        if resolved_locus is None:
            continue
        symmetrized = candidate_symmetrized
        final_locus = resolved_locus
        crystal_locus = candidate_crystal_locus
        diamagnetic_locus = candidate_diamagnetic_locus
        break

    if symmetrize:
        sym_muon_super = tuple(float(v) for v in symmetrized.fractional_positions[-1])
        sym_muon_host = _fold_supercell_fractional_to_host(sym_muon_super, supercell_matrix)
        updated_props = dict(symmetrized.properties)
        updated_props["muon_initial_fractional_position_supercell"] = [
            float(v) for v in sym_muon_super
        ]
        updated_props["muon_symmetrized_fractional_position_host"] = [
            float(v) for v in sym_muon_host
        ]
        symmetrized = Structure(
            label=symmetrized.label,
            origin=symmetrized.origin,
            lattice_vectors=[list(row) for row in symmetrized.lattice_vectors],
            species=list(symmetrized.species),
            fractional_positions=[list(pos) for pos in symmetrized.fractional_positions],
            source_file=symmetrized.source_file,
            parent_structure_id=symmetrized.parent_structure_id,
            properties=updated_props,
        )
    else:
        sym_muon_super = (
            final_locus.fractional_position if final_locus is not None else muon_super_frac
        )
        sym_muon_host = _fold_supercell_fractional_to_host(sym_muon_super, supercell_matrix)

    magnetic_lowered = (
        crystal_locus is not None
        and final_locus is not None
        and final_locus.dimension > crystal_locus.dimension
    )
    failure_reason = ""
    if (
        final_locus is None
        or final_locus.dimension >= 3
        or len(final_locus.constraint_normals_cartesian) == 0
    ):
        if preserve_muon_spin and diamagnetic_locus is not None and diamagnetic_locus.dimension < 3:
            failure_reason = (
                f"Row '{label}' lies on a symmetry element whose operations flip the host "
                "magnetic moments; spin-flipping operations are forbidden for open-shell muonium, "
                "leaving 0 symmetry constraints (general 3D position). "
                "Choose 'Fix muon position' or 'Free' instead."
            )
        elif crystal_locus is not None and crystal_locus.dimension < 3:
            failure_reason = (
                f"Row '{label}' lies on a crystal symmetry element broken by the host's collinear "
                "magnetic order, leaving 0 symmetry constraints (general 3D position). "
                "Choose 'Fix muon position' or 'Free' instead."
            )
        else:
            failure_reason = (
                f"Row '{label}' lies on a general 3D position with 0 symmetry constraints; "
                "'Constrain to symmetry element' requires a 0D, 1D, or 2D symmetry locus. "
                "Choose 'Fix muon position' or 'Free' instead."
            )

    return _SymmetryAnalysis(
        symmetrized_structure=symmetrized,
        muon_supercell_fractional=sym_muon_super,
        muon_host_fractional=sym_muon_host,
        locus=final_locus,
        crystal_locus=crystal_locus,
        diamagnetic_locus=diamagnetic_locus,
        preserve_muon_spin=preserve_muon_spin,
        magnetic_lowered=magnetic_lowered,
        failure_reason=failure_reason,
    )


def preview_muon_symmetry_locus(
    host_structure: Structure,
    *,
    initial_fractional_position: tuple[float, float, float],
    supercell_matrix: SupercellMatrix | None,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    spin_polarized: bool | None = None,
    label: str = "site",
) -> MuonSymmetryLocusPreview:
    """Preview the symmetry locus and constraint count for a muon site without raising on 3D.

    Skips expensive full-structure orbit averaging (which runs only during job
    expansion) and memoizes results by host/site/supercell/spin key so batch
    dialog previews stay fast and responsive.
    """

    canonical_charge = _charge_state_key(charge_state)
    preserve_muon_spin = canonical_charge == MUONIUM_CHARGE_STATE and spin_polarized is not False
    normalized_matrix = None if is_identity_supercell(supercell_matrix) else supercell_matrix
    rounded_pos = (
        round(float(initial_fractional_position[0]), 8),
        round(float(initial_fractional_position[1]), 8),
        round(float(initial_fractional_position[2]), 8),
    )
    host_fp = _host_symmetry_fingerprint(host_structure)
    cache_key = (host_fp, rounded_pos, normalized_matrix, canonical_charge, preserve_muon_spin)
    cached = _PREVIEW_LOCUS_CACHE.get(cache_key)
    if cached is not None:
        _PREVIEW_LOCUS_CACHE.move_to_end(cache_key)
        if not cached.is_constrainable and cached.reason.startswith("Row '"):
            return replace(
                cached,
                reason=cached.reason.replace("Row 'site'", f"Row '{label}'", 1),
            )
        return cached

    analysis = _analyze_muon_symmetry_locus(
        host_structure,
        label="site",
        site_id="preview",
        initial_fractional_position=initial_fractional_position,
        charge_state=canonical_charge,
        supercell_matrix=normalized_matrix,
        preserve_muon_spin=preserve_muon_spin,
        symmetrize=False,
    )
    if (
        analysis.locus is None
        or analysis.locus.dimension >= 3
        or len(analysis.locus.constraint_normals_cartesian) == 0
    ):
        preview = MuonSymmetryLocusPreview(
            dimension=3,
            constraint_count=0,
            locus_summary="General 3D position (0 constraints)",
            is_constrainable=False,
            reason=analysis.failure_reason,
            magnetic_symmetry_lowered=analysis.magnetic_lowered,
        )
    else:
        summary, wyckoff_label, site_symbol = _format_symmetry_locus_summary(
            host_structure,
            analysis.muon_host_fractional,
            dimension=analysis.locus.dimension,
            magnetic_lowered=analysis.magnetic_lowered,
            species_split=_has_split_castep_species(host_structure.species),
        )
        normals = _normals_as_tuples(analysis.locus.constraint_normals_cartesian)
        preview = MuonSymmetryLocusPreview(
            dimension=analysis.locus.dimension,
            constraint_count=len(normals),
            locus_summary=summary,
            is_constrainable=True,
            wyckoff_label=wyckoff_label,
            site_symmetry_symbol=site_symbol,
            magnetic_symmetry_lowered=analysis.magnetic_lowered,
            constraint_normals_cartesian=normals,
        )

    _cache_put(_PREVIEW_LOCUS_CACHE, cache_key, preview, maxsize=_PREVIEW_LOCUS_CACHE_MAX)
    if not preview.is_constrainable and label != "site" and preview.reason.startswith("Row '"):
        return replace(
            preview,
            reason=preview.reason.replace("Row 'site'", f"Row '{label}'", 1),
        )
    return preview


def spin_polarized_changes_symmetry_locus(
    host_structure: Structure,
    row: MuonRelaxationRow,
    *,
    seed_structures: Mapping[UUID, Structure] | None = None,
) -> bool:
    """Return whether toggling ``spin_polarized`` alters ``row``'s symmetry constraint subspace or anchor."""

    if row.muon_constraint != "symmetry":
        return False
    if _charge_state_key(row.charge_state) != MUONIUM_CHARGE_STATE:
        return False
    if not has_nonzero_spins(collinear_spins_from_structure(host_structure)):
        return False
    pol_preview = preview_muon_symmetry_locus(
        host_structure,
        initial_fractional_position=row.initial_fractional_position,
        supercell_matrix=row.supercell_matrix,
        charge_state=row.charge_state,
        spin_polarized=True,
        label=row.label,
    )
    unpol_preview = preview_muon_symmetry_locus(
        host_structure,
        initial_fractional_position=row.initial_fractional_position,
        supercell_matrix=row.supercell_matrix,
        charge_state=row.charge_state,
        spin_polarized=False,
        label=row.label,
    )
    if pol_preview.is_constrainable != unpol_preview.is_constrainable:
        return True
    if pol_preview.dimension != unpol_preview.dimension:
        return True
    if pol_preview.is_constrainable and not _same_normal_subspace(
        pol_preview.constraint_normals_cartesian,
        unpol_preview.constraint_normals_cartesian,
    ):
        return True
    # Even when the muon's normal subspace stays identical (e.g. a 0D point),
    # toggling spin_polarized on a magnetic host can change the retained host
    # stabiliser group and thus the orbit-averaged seed anchor fingerprint.
    if row.workflow_owns_ionic_constraints and row.constraint_anchor_fingerprint is not None:
        toggled_spin = _spin_polarized_disabled(row.parameter_values)
        toggled_row = replace(
            row,
            parameter_values={**row.parameter_values, "spin_polarized": toggled_spin},
        )
        try:
            resolve_muon_row_constraint(
                host_structure, toggled_row, seed_structures=seed_structures
            )
        except ValueError:
            return True
    return False


def resolve_muon_row_constraint(
    host_structure: Structure,
    row: MuonRelaxationRow,
    *,
    seed_structures: Mapping[UUID, Structure] | None = None,
) -> ResolvedMuonConstraint:
    """Resolve the effective structure, normals, and ``IONIC_CONSTRAINTS`` for one muon row."""

    mode = row.muon_constraint
    if mode not in VALID_MUON_CONSTRAINTS:
        raise ValueError(
            f"Unsupported muon constraint mode {mode!r} for row '{row.label}'; "
            f"expected one of {', '.join(VALID_MUON_CONSTRAINTS)}."
        )

    seed_structure = (
        seed_structures.get(row.seed_structure_id)
        if row.seed_structure_id is not None and seed_structures is not None
        else None
    )

    if mode == "free":
        muon_structure = _structure_for_muon_row(host_structure, row, seed_structure=seed_structure)
        muon_super = tuple(float(v) for v in muon_structure.fractional_positions[-1])
        return ResolvedMuonConstraint(
            mode="free",
            structure=muon_structure,
            muon_supercell_fractional=muon_super,
            muon_host_fractional=tuple(float(v) for v in row.initial_fractional_position),
            workflow_owns_ionic_constraints=False,
            locus_dimension=3,
            ionic_constraints=None,
            fix_com=None,
        )

    if mode == "fixed":
        muon_structure = _structure_for_muon_row(host_structure, row, seed_structure=seed_structure)
        muon_super = tuple(float(v) for v in muon_structure.fractional_positions[-1])
        muon_host = _fold_supercell_fractional_to_host(muon_super, row.supercell_matrix)
        normals = FIXED_MUON_CONSTRAINT_NORMALS
        try:
            structure_spec = structure_to_spec(muon_structure)
        except StructureBridgeError as exc:
            raise ValueError(f"Could not convert row '{row.label}' structure: {exc}") from exc
        ionic_constraints = constrained_muon_relaxation_constraints_block(
            structure_spec,
            "H:mu",
            normals,
            anchor_host_centroid=True,
        )
        summary = "Fixed muon position (3 constraints; host centroid anchored)"
        fingerprint = _constraint_anchor_fingerprint(muon_structure, mode="fixed", normals=normals)
        return ResolvedMuonConstraint(
            mode="fixed",
            structure=muon_structure,
            muon_supercell_fractional=muon_super,
            muon_host_fractional=muon_host,
            constraint_normals_cartesian=normals,
            locus_summary=summary,
            anchor_fingerprint=fingerprint,
            workflow_owns_ionic_constraints=True,
            locus_dimension=0,
            ionic_constraints=ionic_constraints,
            fix_com=False,
        )

    canonical_charge = _charge_state_key(row.charge_state)
    preserve_muon_spin = canonical_charge == MUONIUM_CHARGE_STATE and not _spin_polarized_disabled(
        row.parameter_values
    )
    has_locked_anchor = bool(
        row.workflow_owns_ionic_constraints
        and row.constraint_normals_cartesian
        and row.constraint_anchor_fingerprint is not None
    )
    normalized_matrix = (
        None if is_identity_supercell(row.supercell_matrix) else row.supercell_matrix
    )
    rounded_pos = (
        round(float(row.initial_fractional_position[0]), 8),
        round(float(row.initial_fractional_position[1]), 8),
        round(float(row.initial_fractional_position[2]), 8),
    )
    stored_normals_key = tuple(
        (round(float(vec[0]), 8), round(float(vec[1]), 8), round(float(vec[2]), 8))
        for vec in row.constraint_normals_cartesian
    )
    base, host_spins, _crystal_ops, host_fp = _cached_supercell_symmetry(
        host_structure, normalized_matrix
    )
    active_seed = (
        _muon_structure_from_seed(
            seed_structure,
            base,
            host_spins,
            label=row.label,
            site_id=row.site_id,
            initial_fractional_position=row.initial_fractional_position,
            charge_state=canonical_charge,
        )
        if seed_structure is not None
        else None
    )
    seed_fp = _host_symmetry_fingerprint(active_seed) if active_seed is not None else ""
    cache_key = (
        host_fp,
        seed_fp,
        rounded_pos,
        normalized_matrix,
        canonical_charge,
        preserve_muon_spin,
        stored_normals_key,
    )
    cached_sym = _RESOLVED_SYMMETRY_CACHE.get(cache_key)
    if cached_sym is not None:
        _RESOLVED_SYMMETRY_CACHE.move_to_end(cache_key)
        (
            cached_positions,
            muon_super,
            muon_host,
            normals,
            summary,
            fingerprint,
            dimension,
        ) = cached_sym
        muon_template = (
            active_seed
            if active_seed is not None
            else _build_muon_structure_from_base(
                base,
                host_spins,
                label=row.label,
                site_id=row.site_id,
                initial_fractional_position=row.initial_fractional_position,
                charge_state=canonical_charge,
                supercell_matrix=normalized_matrix,
            )
        )
        updated_props = dict(muon_template.properties)
        updated_props["muon_initial_fractional_position_supercell"] = [float(v) for v in muon_super]
        updated_props["muon_symmetrized_fractional_position_host"] = [float(v) for v in muon_host]
        sym_structure = Structure(
            label=muon_template.label,
            origin=muon_template.origin,
            lattice_vectors=[list(vec) for vec in muon_template.lattice_vectors],
            species=list(muon_template.species),
            fractional_positions=[list(pos) for pos in cached_positions],
            source_file=muon_template.source_file,
            parent_structure_id=muon_template.parent_structure_id,
            properties=updated_props,
        )
    else:
        analysis = _analyze_muon_symmetry_locus(
            host_structure,
            label=row.label,
            site_id=row.site_id,
            initial_fractional_position=row.initial_fractional_position,
            charge_state=canonical_charge,
            supercell_matrix=normalized_matrix,
            preserve_muon_spin=preserve_muon_spin,
            symmetrize=True,
            seed_structure=seed_structure,
        )
        if (
            analysis.locus is None
            or analysis.locus.dimension >= 3
            or len(analysis.locus.constraint_normals_cartesian) == 0
        ):
            if has_locked_anchor:
                raise ValueError(
                    f"Row '{row.label}': cannot alter parameters in a way that breaks the locked "
                    "symmetry constraint subspace; configure a fresh run instead."
                )
            raise ValueError(analysis.failure_reason)

        resolved_normals = _normals_as_tuples(analysis.locus.constraint_normals_cartesian)
        # Preserve stored orthonormal normals verbatim when continuing/re-expanding on
        # the same symmetry subspace so normal sign/basis conventions never drift.
        if row.constraint_normals_cartesian:
            if _same_normal_subspace(row.constraint_normals_cartesian, resolved_normals):
                normals = tuple(
                    (float(vec[0]), float(vec[1]), float(vec[2]))
                    for vec in row.constraint_normals_cartesian
                )
            elif has_locked_anchor:
                raise ValueError(
                    f"Row '{row.label}': cannot alter parameters in a way that changes the locked "
                    "symmetry constraint subspace; configure a fresh run instead."
                )
            else:
                normals = resolved_normals
        else:
            normals = resolved_normals

        sym_structure = analysis.symmetrized_structure
        muon_super = analysis.muon_supercell_fractional
        muon_host = analysis.muon_host_fractional
        dimension = analysis.locus.dimension
        summary, _wyckoff_label, _site_symbol = _format_symmetry_locus_summary(
            host_structure,
            muon_host,
            dimension=dimension,
            magnetic_lowered=analysis.magnetic_lowered,
            species_split=_has_split_castep_species(host_structure.species),
        )
        fingerprint = _constraint_anchor_fingerprint(
            sym_structure, mode="symmetry", normals=normals
        )
        _cache_put(
            _RESOLVED_SYMMETRY_CACHE,
            cache_key,
            (
                [list(pos) for pos in sym_structure.fractional_positions],
                muon_super,
                muon_host,
                normals,
                summary,
                fingerprint,
                dimension,
            ),
            maxsize=_RESOLVED_SYMMETRY_CACHE_MAX,
        )

    if has_locked_anchor and (
        not _same_normal_subspace(row.constraint_normals_cartesian, normals)
        or fingerprint != row.constraint_anchor_fingerprint
    ):
        raise ValueError(
            f"Row '{row.label}': cannot alter parameters in a way that changes the locked "
            "symmetry constraint subspace or symmetrised seed geometry; configure a fresh run instead."
        )

    try:
        structure_spec = structure_to_spec(sym_structure)
    except StructureBridgeError as exc:
        raise ValueError(f"Could not convert row '{row.label}' structure: {exc}") from exc
    ionic_constraints = constrained_muon_relaxation_constraints_block(
        structure_spec,
        "H:mu",
        normals,
        anchor_host_centroid=True,
    )
    return ResolvedMuonConstraint(
        mode="symmetry",
        structure=sym_structure,
        muon_supercell_fractional=muon_super,
        muon_host_fractional=muon_host,
        constraint_normals_cartesian=normals,
        locus_summary=summary,
        anchor_fingerprint=fingerprint,
        workflow_owns_ionic_constraints=True,
        locus_dimension=dimension,
        ionic_constraints=ionic_constraints,
        fix_com=False,
    )


#: Page default written when a row inherits no project cutoff and sets no basis itself.
_DEFAULT_BASIS_PRECISION = "FINE"


def _build_relaxation_default_templates(
    base_defaults: Mapping[str, object],
    *,
    project_xc_functional: str | None,
    project_cutoff_energy: float | None,
    extra_cell: InputTemplate | None = None,
) -> tuple[InputTemplate | None, InputTemplate, InputTemplate]:
    """Build the three per-row defaults layers once per expansion.

    Returns ``(with_cutoff, with_basis, without_basis)``: the project cutoff
    layer (``None`` when the project has no cutoff), the fallback
    ``BASIS_PRECISION : FINE`` layer, and the bare layer for rows that supply
    their own ``cut_off_energy`` without an inherited project cutoff.
    """

    def _template(values: Mapping[str, object], cutoff: float | None) -> InputTemplate:
        built = template_from_values(
            seed_workflow_defaults(
                values,
                project_xc_functional=project_xc_functional,
                project_cutoff_energy=cutoff,
            )
        )
        return built if extra_cell is None else merge_templates(built, extra_cell)

    with_cutoff = (
        _template(base_defaults, project_cutoff_energy)
        if project_cutoff_energy is not None
        else None
    )
    with_basis = _template({**base_defaults, "basis_precision": _DEFAULT_BASIS_PRECISION}, None)
    without_basis = _template(base_defaults, None)
    return with_cutoff, with_basis, without_basis


def _relaxation_defaults_for_row(
    row_values: Mapping[str, object],
    *,
    project_cutoff_energy: float | None,
    defaults_with_cutoff: InputTemplate | None,
    defaults_with_basis: InputTemplate,
    defaults_without_basis: InputTemplate,
) -> InputTemplate:
    """Pick the defaults layer for one relaxation row.

    A row inherits the project cutoff unless it sets an either-or partner
    (``basis_precision``) itself (:func:`inherited_project_cutoff`). Without an
    inherited cutoff, a row that supplies its own ``cut_off_energy`` gets no
    ``basis_precision`` default alongside it; every other row gets
    ``BASIS_PRECISION : FINE`` (overridden when the row sets its own precision).
    """

    if (
        defaults_with_cutoff is not None
        and inherited_project_cutoff(project_cutoff_energy, row_values) is not None
    ):
        return defaults_with_cutoff
    if row_values_has_keyword(row_values, "cut_off_energy"):
        return defaults_without_basis
    return defaults_with_basis


def expand_pristine_relaxation_jobs(
    *,
    host_structure: Structure,
    config: PristineRelaxationConfig,
    project_cutoff_energy: float | None,
    project_kpoint_grid: tuple[int, int, int] | None,
    project_kpoint_reference_lattice: list[list[float]] | None,
    project_xc_functional: str | None = None,
) -> AdapterExpansion:
    """Expand pristine-relaxation UI config to workflow job specs."""

    if not config.rows:
        raise ValueError("At least one pristine-relaxation row must be configured.")

    defaults_with_cutoff, defaults_with_basis, defaults_without_basis = (
        _build_relaxation_default_templates(
            {
                "task": "GEOMETRYOPTIMIZATION",
                "geom_max_iter": 300,
                "symmetry_generate": True,
                "write_cell_structure": True,
            },
            project_xc_functional=project_xc_functional,
            project_cutoff_energy=project_cutoff_energy,
        )
    )
    reference_lattice = kpoint_reference_lattice(project_kpoint_reference_lattice, host_structure)

    jobs: list[tuple[RelaxationJobConfig, InputTemplate]] = []
    kpoint_adjustments: list[KpointAdjustment] = []
    seen_labels: set[str] = set()
    for row in config.rows:
        label = require_row_label(row.label, workflow="pristine-relaxation")
        claim_unique_name(label, seen_labels, workflow="pristine-relaxation")
        workflow_defaults = _relaxation_defaults_for_row(
            row.parameter_values,
            project_cutoff_energy=project_cutoff_energy,
            defaults_with_cutoff=defaults_with_cutoff,
            defaults_with_basis=defaults_with_basis,
            defaults_without_basis=defaults_without_basis,
        )

        # WRITE_CELL_STRUCTURE is controlled by the pristine-relaxation workflow
        # and must stay enabled to guarantee -out.cell output files.
        prepared = prepare_row(
            label=label,
            structure=structure_for_row(host_structure, row),
            parameter_values=row.parameter_values,
            template_from_values=template_from_values,
            supercell_matrix=row.supercell_matrix,
            project_kpoint_grid=project_kpoint_grid,
            reference_lattice=reference_lattice,
            drop=("write_cell_structure",),
        )
        if prepared.kpoint_adjustment is not None:
            kpoint_adjustments.append(prepared.kpoint_adjustment)

        jobs.append(
            (
                RelaxationJobConfig(
                    label=label,
                    structure=prepared.structure,
                    fix_all_cell=row.fix_all_cell,
                    kpoint_grid=prepared.kpoint_grid,
                    cell_overrides=prepared.template.cell,
                    param_overrides=prepared.template.param,
                    provenance={
                        "supercell_matrix": (
                            [list(line) for line in row.supercell_matrix]
                            if row.supercell_matrix is not None
                            else None
                        )
                    },
                ),
                workflow_defaults,
            )
        )

    expanded = [
        spec
        for job_config, workflow_defaults in jobs
        for spec in expand_relaxation_jobs(
            jobs=(job_config,),
            name_prefix=config.name_prefix,
            workflow_defaults=workflow_defaults,
            tags=("pristine_relaxation",),
        )
    ]
    return AdapterExpansion(jobs=tuple(expanded), kpoint_adjustments=tuple(kpoint_adjustments))


def expand_muon_relaxation_jobs(
    *,
    host_structure: Structure,
    config: MuonRelaxationConfig,
    project_cutoff_energy: float | None,
    project_kpoint_grid: tuple[int, int, int] | None,
    project_kpoint_reference_lattice: list[list[float]] | None,
    project_xc_functional: str | None = None,
    seed_structures: Mapping[UUID, Structure] | None = None,
) -> AdapterExpansion:
    """Expand staged muon sites to fixed-cell CASTEP geometry-optimization jobs."""

    if not config.rows:
        raise ValueError("At least one muon-relaxation row must be staged.")

    species_mass_block = BlockSection("species_mass", (("H:mu", MUON_MASS_AMU),), unit="AMU")
    defaults_with_cutoff, defaults_with_basis, defaults_without_basis = (
        _build_relaxation_default_templates(
            {
                "task": "GEOMETRYOPTIMIZATION",
                "geom_max_iter": 300,
                "write_cell_structure": True,
            },
            project_xc_functional=project_xc_functional,
            project_cutoff_energy=project_cutoff_energy,
            extra_cell=InputTemplate(cell=CellTemplate(extra_blocks=(species_mass_block,))),
        )
    )
    reference_lattice = kpoint_reference_lattice(project_kpoint_reference_lattice, host_structure)

    kpoint_adjustments: list[KpointAdjustment] = []
    expanded_jobs: list[JobSpec] = []
    seen_keys: set[str] = set()
    for row in config.rows:
        # Imported rows describe calculations already run outside MuFinder; they
        # are read-only and never expanded into new CASTEP inputs.
        if row.imported:
            continue
        label = require_row_label(row.label, workflow="muon-relaxation")
        charge_state = _charge_state_key(row.charge_state)
        charge_prefix = muon_charge_state_prefix(charge_state)
        claim_unique_name(
            f"{charge_prefix}:{label}",
            seen_keys,
            workflow="muon-relaxation",
        )
        workflow_defaults = _relaxation_defaults_for_row(
            row.parameter_values,
            project_cutoff_energy=project_cutoff_energy,
            defaults_with_cutoff=defaults_with_cutoff,
            defaults_with_basis=defaults_with_basis,
            defaults_without_basis=defaults_without_basis,
        )

        resolved_constraint = resolve_muon_row_constraint(
            host_structure, row, seed_structures=seed_structures
        )

        prepared = prepare_row(
            label=label,
            structure=resolved_constraint.structure,
            parameter_values=row.parameter_values,
            template_from_values=template_from_values,
            supercell_matrix=row.supercell_matrix,
            project_kpoint_grid=project_kpoint_grid,
            reference_lattice=reference_lattice,
            drop=("task", "write_cell_structure", "charge", "fix_all_cell"),
        )
        if prepared.kpoint_adjustment is not None:
            kpoint_adjustments.append(
                replace(prepared.kpoint_adjustment, row_key=f"{charge_prefix}:{label}")
            )

        param = prepared.template.param
        forced_keywords = [KeywordAssignment("charge", muon_charge_for_state(charge_state))]
        # Muonium is open-shell, so default to a spin-polarised SCF. Left as a default (not locked
        # like charge) so the user can still override it from the param dialog.
        if charge_state == MUONIUM_CHARGE_STATE and not row_values_has_keyword(
            prepared.values, "spin_polarized"
        ):
            forced_keywords.append(KeywordAssignment("spin_polarized", True))
        param_overrides = ParamTemplate(
            keywords=(tuple(param.keywords) if param is not None else ()) + tuple(forced_keywords),
            extra_blocks=tuple(param.extra_blocks) if param is not None else (),
            cleared_keywords=tuple(param.cleared_keywords) if param is not None else (),
        )

        provenance: dict[str, object] = {
            "site_id": str(row.site_id),
            "charge_state": charge_state,
            "calc_type": muon_relaxation_calc_type(charge_state),
            "supercell_matrix": (
                [list(line) for line in row.supercell_matrix]
                if row.supercell_matrix is not None
                else None
            ),
            "muon_initial_fractional_position_host": [
                float(value) for value in row.initial_fractional_position
            ],
            "muon_initial_fractional_position_supercell": list(
                resolved_constraint.muon_supercell_fractional
            ),
        }
        if row.seed_structure_id is not None and (
            resolved_constraint.structure.properties.get("muon_seed_structure_id")
            == str(row.seed_structure_id)
        ):
            provenance["seed_structure_id"] = str(row.seed_structure_id)
        if resolved_constraint.workflow_owns_ionic_constraints:
            provenance["muon_constraint"] = resolved_constraint.mode
            provenance["constraint_normals_cartesian"] = [
                [float(component) for component in normal]
                for normal in resolved_constraint.constraint_normals_cartesian
            ]
            provenance["constraint_locus_summary"] = resolved_constraint.locus_summary
            provenance["constraint_anchor_fingerprint"] = resolved_constraint.anchor_fingerprint
            provenance["workflow_owns_ionic_constraints"] = True
            if resolved_constraint.mode == "symmetry":
                provenance["muon_symmetrized_fractional_position_host"] = list(
                    resolved_constraint.muon_host_fractional
                )

        row_jobs = expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label=label,
                    structure=prepared.structure,
                    fix_all_cell=True,
                    kpoint_grid=prepared.kpoint_grid,
                    cell_overrides=prepared.template.cell,
                    param_overrides=param_overrides,
                    fix_com=resolved_constraint.fix_com,
                    ionic_constraints=resolved_constraint.ionic_constraints,
                    provenance=provenance,
                ),
            ),
            name_prefix=charge_prefix,
            workflow_defaults=workflow_defaults,
            tags=("muon_relaxation", charge_prefix),
        )
        expanded_jobs.extend(
            replace(
                spec,
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                provenance={**spec.provenance, "workflow": "muon_relaxation"},
            )
            for spec in row_jobs
        )

    return AdapterExpansion(jobs=tuple(expanded_jobs), kpoint_adjustments=tuple(kpoint_adjustments))


def suggested_grid_for_row(
    *,
    host_lattice: list[list[float]],
    row_matrix: SupercellMatrix | None,
    reference_lattice: list[list[float]] | None,
    reference_grid: tuple[int, int, int] | None,
) -> tuple[int, int, int] | None:
    """Return the suggested k-point grid for one row based on supercell choice."""

    if reference_grid is None:
        return None

    if is_identity_supercell(row_matrix) and not reference_is_supercell_of(
        reference_lattice, host_lattice
    ):
        return reference_grid

    row_lattice = [
        [float(value) for value in vector]
        for vector in supercell_lattice_vectors(
            host_lattice,
            row_matrix or ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
    ]
    base_lattice = reference_lattice if reference_lattice is not None else host_lattice
    return equivalent_grid_for_supercell(base_lattice, reference_grid, row_lattice)
