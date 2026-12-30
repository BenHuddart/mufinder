"""Read-only source-candidate queries over a :class:`ProjectDocument`.

The quantum-corrections, energy-barriers and relaxation-analysis surfaces each
start from a list of completed upstream calculations: relaxed muon sites, the
diffusion paths generated between two of them, completed NEB results, and the
completed pristine and muon relaxations. This module builds those lists from the
project document, together with the labels, seed names and stored ``sources``
entries derived from them and the settings a follow-on row inherits from its
source relaxation's input files. Every function here only reads; none mutates
project state or touches a widget.

Inputs that belong to a workflow controller (a definition's deserialized rows,
the row-to-job binding, the live row states) are resolved by the caller and
passed in, so this module depends on nothing above the ``services`` layer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field, replace
from datetime import datetime
from enum import Enum
import math
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

import numpy as np

from mufinder.domain.charge_states import charge_qualified_row_key
from mufinder.castep_io.cell_parser import CellParseError, ParsedCell, parse_cell_file
from mufinder.castep_io.param_parser import (
    established_spin_polarization,
    parse_param_assignments,
    run_is_spin_polarized,
)
from mufinder.castep_io.ts_parser import TransitionStateImage
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.charge_states import (
    MUON_RELAXATION_CHARGES,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
    muon_charge_state_prefix,
    muon_relaxation_charge_state,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.magnetic_properties import (
    atomic_spins_from_structure,
    collinear_spins_from_structure,
    has_nonzero_spins,
    propagation_vector_from_structure,
)
from mufinder.domain.workflows import ROW_JOB_MAPPING_KEYS, stage_spec
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    MuonSite,
    Result,
    StoppingSite,
    Structure,
    as_aware_utc,
    is_transition_state_for_charge,
    site_transition_state_charges,
)
from mufinder.persistence.codec import float_triplet_or_none, uuid_or_none
from mufinder.science.ase_bridge import is_muon_label
from mufinder.science.energy_barriers import (
    cell_host_drift,
    EnergyBarrierError,
    MagneticCounterpart,
    MuonPath,
    enumerate_distinct_muon_paths,
    equivalent_path_indexes,
    hop_endpoints_reachable,
    hop_symmetry_copies,
    hop_symmetry_operations,
    magnetic_counterparts,
)
from mufinder.science.spin_symmetry import SpinSymmetry
from mufinder.science.lattice import (
    lattice_frac_to_cart,
    nearest_image_distance_matrix,
    wrap_fractional,
)
from mufinder.science.muon_distortion import pair_seed_host_ions_to_base
from mufinder.science.quantum_phonons import NON_POSITIVE_MUON_MODES_WARNING
from mufinder.science.relaxation_analysis import (
    RelaxedMuonSite,
    grouped_relative_energies,
    muon_fractional_position_from_cell,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    species_element_symbol,
)
from mufinder.science.supercell import build_supercell_structure
from mufinder.services.hessian_wording import hessian_verdict_wording
from mufinder.services.job_paths import (
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
    JobInputOwners,
    job_seed_name,
    conflicting_relaxation_outputs,
)
from mufinder.services.job_results import (
    extract_total_energy,
    latest_runs_by_job,
    parse_numeric,
    total_energy_for_job,
)
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    active_host_structure,
    definitions_for_stage,
    job_for_mapping_key,
)
from mufinder.services.project_summary import (
    muon_relaxation_job_for_row,
    muon_relaxation_row_jobs,
)
from mufinder.services.quantum_results import (
    DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A,
    PHONON_SCOPE_FULL_CELL,
    PHONON_SCOPE_MUON_ONLY,
    HessianSaddleVerdict,
    HessianVerdictKind,
    PhononScopeName,
    SOURCE_CONVERGED_NEB_PEAK_KEY,
    evaluate_hessian_saddle_verdict,
    has_non_positive_muon_mode,
    phonon_scope_from_result_data,
    phonon_warnings_from_result_data,
)
from mufinder.services.study_findings import input_fingerprint
from mufinder.services.supercell_assets import supercell_display_label
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
    is_pair_source,
    merge_serialized_sources,
)
from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.workflow.naming import compact_job_name, job_name
from mufinder.workflow.quantum import (
    QUANTUM_PHONON_CALC_TYPE,
    QUANTUM_PHONON_SET_CALC_TYPE,
    quantum_source_eligibility,
)

#: ``ui_state`` key of the Energy Barriers form, which holds the generated paths.
ENERGY_BARRIERS_FORM_STATE_KEY = "energy_barriers_form"

#: ``MuonSite.properties`` key naming the charge state whose relaxation of the
#: site keys by the bare site id. Written when the site is first relaxed (or
#: pre-stamped when creating an unrelaxed transition state) and never changed,
#: so that key keeps naming one charge state.
SITE_KEY_CHARGE_STATE_PROPERTY = "source_key_charge_state"

#: Key in a site's ``transition_state`` metadata recording that it was saved from the climbing
#: image of a converged NEB band: the peak's charge state and geometry fingerprint, and the
#: force tolerance the band converged to when its inputs gave one.
CONVERGED_NEB_PEAK_META = "converged_neb_peak"

#: The Quantum Corrections definition mapping that binds each row to its phonon job.
PHONON_JOB_MAPPING = "phonon_job_ids_by_label"
#: The relaxation run each Quantum Corrections row's phonon inputs were last written from.
PHONON_SOURCE_RUN_MAPPING = "phonon_source_run_ids_by_label"
#: The geometry fingerprint each Quantum Corrections row's phonon inputs were last written from.
PHONON_SOURCE_FINGERPRINT_MAPPING = "phonon_source_fingerprints_by_label"


@dataclass(frozen=True, slots=True)
class QuantumSourceCandidate:
    """A relaxed muon site in one charge state, eligible as a quantum-corrections or barrier endpoint.

    A site relaxed in both charge states gives one candidate per charge state.
    ``key`` is the site id for the relaxation the site's own link records and
    ``"{site id}:{charge-state prefix}"`` for a relaxation in another charge
    state (see :func:`quantum_source_key`). ``total_energy_eV`` is that
    relaxation's absolute final total energy.
    """

    key: str
    site: MuonSite
    run: CalculationRun
    job: Job
    structure: Structure
    total_energy_eV: float | None = None


@dataclass(frozen=True, slots=True)
class UnrelaxedTransitionStateSource:
    """An opt-in unrelaxed transition-state geometry for muon-only Hessian pre-screening.

    Returned only by :func:`eligible_phonon_source_candidates` when
    ``include_unrelaxed_transition_states=True``. ``geometry_fingerprint`` binds
    any pre-screen phonon job strictly to this exact structure so relaxing,
    nudging, or editing the transition state invalidates the pre-screen ZPE.
    ``is_converged_neb_peak`` marks a geometry that is still the climbing image
    of a converged NEB band (:func:`is_converged_neb_peak`), and
    ``neb_force_tolerance_eV_per_A`` is the tolerance that band converged to.
    """

    key: str
    site: MuonSite
    charge_state: str
    structure: Structure
    geometry_fingerprint: str
    seed_structure_id: UUID | None = None
    supercell_matrix: tuple[tuple[int, int, int], ...] | None = None
    total_energy_eV: None = None
    is_unrelaxed: bool = True
    is_converged_neb_peak: bool = False
    neb_force_tolerance_eV_per_A: float | None = None


PhononSourceCandidate = QuantumSourceCandidate | UnrelaxedTransitionStateSource


@dataclass(frozen=True, slots=True)
class RelaxationComparability:
    """Whether a set of relaxed muon sites share comparable total-energy settings."""

    comparable: bool
    reasons: tuple[str, ...] = ()
    calculation_keys: Mapping[str, tuple[object, ...]] = dataclass_field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BarrierEvaluation:
    """Classical and zero-point-corrected barrier evaluation for one saddle source."""

    source_kind: Literal["direct_saddle", "neb_peak"]
    comparable: bool
    classical_forward_eV: float | None = None
    classical_reverse_eV: float | None = None
    endpoint_delta_eV: float | None = None
    quantum_forward_eV: float | None = None
    quantum_reverse_eV: float | None = None
    reactant_zpe_eV: float | None = None
    product_zpe_eV: float | None = None
    saddle_zpe_eV: float | None = None
    reactant_zpe_scope: PhononScopeName | None = None
    product_zpe_scope: PhononScopeName | None = None
    saddle_zpe_scope: PhononScopeName | None = None
    saddle_geometry_fingerprint: str | None = None
    saddle_verdict: HessianSaddleVerdict | None = None
    mixed_zpe_scopes: bool = False
    uses_unrelaxed_saddle_zpe: bool = False
    zpe_exceeds_classical_forward: bool = False
    zpe_exceeds_classical_reverse: bool = False
    incomparability_reasons: tuple[str, ...] = ()
    provenance_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PathBarrierSummary:
    """Separated direct-saddle and NEB-peak barrier evaluations for one diffusion path."""

    reactant_key: str
    product_key: str
    saddle_key: str | None = None
    endpoints_comparable: bool = True
    incomparability_reasons: tuple[str, ...] = ()
    direct_saddle: BarrierEvaluation | None = None
    neb_peak: BarrierEvaluation | None = None
    geometries_differ: bool = False


@dataclass(frozen=True, slots=True)
class EnergyBarrierSourceCandidate:
    """One generated diffusion path between two relaxed endpoints."""

    key: str
    reactant: QuantumSourceCandidate
    product: QuantumSourceCandidate
    path: MuonPath
    path_index: int


@dataclass(frozen=True, slots=True)
class EnergyBarrierNebCandidate:
    """Endpoint path source eligible for NEB generation.

    NEB is seeded directly from the two relaxed endpoints; CASTEP interpolates
    the band between them, so no transition-state search is required.
    """

    key: str
    source: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class EnergyBarrierCompletedNebCandidate:
    """Completed NEB result eligible for preview."""

    key: str
    run: CalculationRun
    job: Job
    result: Result


@dataclass(frozen=True, slots=True)
class CompletedRelaxationAnalysisSource:
    """Source row for a completed muon structural relaxation."""

    job_id: UUID
    job_label: str
    charge_state: str
    structure_id: UUID
    site_id: UUID | None
    folded_fractional_position: tuple[float, float, float]
    total_energy_ev: float | None
    #: What makes two relaxations' total energies comparable: the supercell and the
    #: energy-defining settings their row stores (:func:`relaxation_calculation_key`).
    calculation: tuple[object, ...] = ()

    def to_relaxed_site(self, host_structure: Structure) -> RelaxedMuonSite:
        cart = tuple(
            float(value)
            for value in (
                np.asarray(self.folded_fractional_position, dtype=float)
                @ np.asarray(host_structure.lattice_vectors, dtype=float)
            ).tolist()
        )
        return RelaxedMuonSite(
            job_id=self.job_id,
            job_label=self.job_label,
            charge_state=self.charge_state,
            structure_id=self.structure_id,
            site_id=self.site_id,
            folded_fractional_position=self.folded_fractional_position,
            cartesian_position_ang=cart,
            total_energy_ev=self.total_energy_ev,
        )


@dataclass(frozen=True, slots=True)
class CompletedPristineJob:
    """Display row describing one completed pristine-relaxation job."""

    job_id: UUID
    job_label: str
    structure_id: UUID
    supercell_label: str
    status: str
    total_energy: float | None
    lattice_a: float | None
    lattice_b: float | None
    lattice_c: float | None
    parameter_values: dict[str, object]
    fix_all_cell: bool | None = None
    host_lattice_lengths: tuple[float, float, float] | None = None


class PristineRelaxationRowLike(Protocol):
    """The pristine-relaxation row fields :func:`completed_pristine_relaxation_jobs` reads."""

    label: str
    parameter_values: Mapping[str, object]
    supercell_matrix: Sequence[Sequence[int]] | None
    fix_all_cell: bool


class RelaxationRowStateLike(Protocol):
    """The row-state fields :func:`completed_pristine_relaxation_jobs` reads."""

    status: str
    job_id: UUID | None
    total_energy: float | None
    lattice_a: float | None
    lattice_b: float | None
    lattice_c: float | None


#: One muon-relaxation row resolved by its controller:
#: ``(row label, charge state, source site id, bound job)``.
MuonRelaxationRowJob = tuple[str, str, UUID | None, Job | None]


# --- serialized source fields -------------------------------------------------


def uuid_from_source(source: Mapping[str, object], key: str) -> UUID | None:
    """Return ``source[key]`` parsed as a UUID, or ``None`` when absent or invalid."""

    raw = source.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None


def fractional_triplet_from_source(
    source: Mapping[str, object], key: str
) -> tuple[float, float, float]:
    """Return ``source[key]`` as three floats; raise ``ValueError`` when malformed."""

    raw = source.get(key)
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"Expected three fractional coordinates for {key}.")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def float_from_source(source: Mapping[str, object], key: str) -> float | None:
    """Return ``source[key]`` as a float, or ``None`` when absent or not numeric."""

    raw = source.get(key)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


# --- quantum-corrections sources ----------------------------------------------


def charge_state_for_job(job: Job | None) -> str | None:
    """Return the muon charge state a muon-relaxation job ran in, if any."""

    return None if job is None else muon_relaxation_charge_state(job.calc_type)


def job_charge_states(document: ProjectDocument | None, jobs: Iterable[Job]) -> dict[UUID, str]:
    """Resolve dashboard charges in one pass over each relevant stage's row bindings.

    Relaxations carry their own charge. A downstream job inherits the charge of
    its stored source, even when two rows refer to the same site. Never infer
    a charge from a job label or default an unknown source to a positive muon.
    """

    charges: dict[UUID, str] = {}
    pending: dict[WorkflowStage, set[UUID]] = {}
    for job in jobs:
        if charge := charge_state_for_job(job):
            charges[job.id] = charge
        elif job.workflow_stage in {
            WorkflowStage.QUANTUM_CORRECTIONS,
            WorkflowStage.HYPERFINE_COUPLING,
            WorkflowStage.ENERGY_BARRIERS,
        }:
            pending.setdefault(job.workflow_stage, set()).add(job.id)
    if document is None:
        return charges

    for stage, wanted in pending.items():
        barriers = stage == WorkflowStage.ENERGY_BARRIERS
        paths = (
            {str(s.get("key")): s for s in energy_barrier_generated_sources(document)}
            if barriers
            else {}
        )
        for definition in definitions_for_stage(document, stage):
            entries = _stored_sources_by_key(definition)
            runs = definition.parameters.get(PHONON_SOURCE_RUN_MAPPING)
            for key, job_id in _source_row_jobs(definition):
                if job_id not in wanted:
                    continue
                source = entries.get(key, {})
                if barriers:
                    charge = stored_hop_charge_state(document, source or paths.get(key, {}))
                else:
                    run_id = runs.get(key) if isinstance(runs, Mapping) else None
                    charge = _stored_site_charge(document, source, run_id) or _site_key_charge(
                        document, key
                    )
                if charge in {POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE}:
                    charges[job_id] = charge
                    wanted.remove(job_id)
            if not wanted:
                break
    return charges


def _stored_site_charge(
    document: ProjectDocument, source: Mapping[str, object], run_id: object = None
) -> str | None:
    charge = canonical_charge_state(str(source.get("charge_state") or ""))
    if charge:
        return charge
    job = _document_entity(document.jobs, source.get("source_relaxation_job_id"))
    if isinstance(job, Job) and (charge := charge_state_for_job(job)):
        return charge
    run = _document_entity(document.runs, source.get("source_relaxation_run_id") or run_id)
    if isinstance(run, CalculationRun) and run.job_id:
        return charge_state_for_job(document.jobs.get(run.job_id))
    return None


def _site_key_charge(document: ProjectDocument, key: str) -> str | None:
    site_id, _, suffix = key.partition(":")
    if suffix.strip():
        charge = canonical_charge_state(suffix)
        return charge if charge in {POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE} else None
    site = _document_entity(document.sites, site_id)
    return site_key_charge_state(document, site) if isinstance(site, MuonSite) else None


def charge_state_label_for_job(job: Job | None) -> str:
    """Return the user-facing charge-state label of a muon-relaxation job, or ``""``."""

    charge_state = charge_state_for_job(job)
    return muon_charge_state_label(charge_state) if charge_state is not None else ""


def site_linked_charge_state(document: ProjectDocument, site: MuonSite) -> str | None:
    """Return the charge state of the relaxation ``site``'s own link records, if any."""

    run = document.runs.get(site.relaxation_run_id) if site.relaxation_run_id is not None else None
    job = document.jobs.get(run.job_id) if run is not None and run.job_id is not None else None
    return charge_state_for_job(job)


def site_key_charge_state(document: ProjectDocument, site: MuonSite) -> str | None:
    """Return the charge state whose relaxation of ``site`` keys by the bare site id.

    The charge state recorded under :data:`SITE_KEY_CHARGE_STATE_PROPERTY`, else
    (a site linked before the property existed) the charge state of the
    relaxation the site's own link records.
    """

    raw = site.properties.get(SITE_KEY_CHARGE_STATE_PROPERTY)
    stored = canonical_charge_state(raw) if isinstance(raw, str) else None
    return stored or site_linked_charge_state(document, site)


def site_source_key_for_charge(
    document: ProjectDocument,
    site: MuonSite,
    charge_state: str | None,
) -> str:
    """Return the canonical source key of ``site`` in ``charge_state``.

    The charge state :func:`site_key_charge_state` names keys by the bare site
    id (so pre-stamping :data:`SITE_KEY_CHARGE_STATE_PROPERTY` on an unrelaxed
    transition state keeps its key stable when its first relaxation completes);
    any other charge state keys by ``"{site id}:{charge-state prefix}"``.
    """

    canonical = canonical_charge_state(charge_state)
    if canonical is None or canonical == site_key_charge_state(document, site):
        return str(site.id)
    return f"{site.id}:{muon_charge_state_prefix(canonical)}"


def quantum_source_key(document: ProjectDocument, site: MuonSite, job: Job | None) -> str:
    """Return the source key of ``site`` relaxed by ``job``.

    The relaxation in the charge state :func:`site_key_charge_state` names keys
    by the site id, so sources stored before a site could be relaxed in both
    charge states keep their keys, and resetting that relaxation never hands
    the key to the other charge state; a relaxation in another charge state
    keys by ``"{site id}:{charge-state prefix}"``.
    """

    return site_source_key_for_charge(document, site, charge_state_for_job(job))


def phonon_job_for_row(
    document: ProjectDocument, definition: CalculationDefinition | None, key: str
) -> Job | None:
    """Return the row's phonon job, falling back to the ``job_ids_by_label`` alias."""

    job = job_for_mapping_key(
        document,
        definition,
        key,
        mapping_name=PHONON_JOB_MAPPING,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
    )
    if job is not None:
        return job
    return job_for_mapping_key(document, definition, key, calc_type=QUANTUM_PHONON_CALC_TYPE)


def quantum_phonon_definitions(document: ProjectDocument) -> list[CalculationDefinition]:
    """Return active then historical Quantum Corrections phonon definitions, newest first."""

    active = active_definition(
        document,
        WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
    )
    definitions = [active] if active is not None else []
    historical = [
        definition
        for definition in document.calculations.values()
        if definition.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
        and definition.calc_type == QUANTUM_PHONON_SET_CALC_TYPE
        and definition is not active
    ]
    historical.sort(key=lambda item: as_aware_utc(item.created_at), reverse=True)
    definitions.extend(historical)
    return definitions


def find_phonon_job_for_source_key(
    document: ProjectDocument,
    source_key: str,
    *,
    completed_results: Mapping[UUID, Result] | None = None,
) -> tuple[CalculationDefinition | None, Job | None, Result | None]:
    """Return ``(definition, job, result)`` for ``source_key`` from its newest quantum definition.

    Searches the active Quantum Corrections definition first, then historical
    definitions newest-first. The first definition binding a non-``None`` job
    for ``source_key`` is authoritative: when ``completed_results`` is given
    and that job is completed with an entry in ``completed_results``, returns
    ``(definition, job, completed_results[job.id])``; otherwise returns
    ``(definition, job, None)`` immediately so an active or failed re-run never
    falls through to a superseded historical completed result.
    """

    if not source_key:
        return None, None, None
    for definition in quantum_phonon_definitions(document):
        job = phonon_job_for_row(document, definition, source_key)
        if job is None:
            continue
        if (
            completed_results is not None
            and job.status == JobStatus.COMPLETED
            and job.id in completed_results
        ):
            return definition, job, completed_results[job.id]
        return definition, job, None
    return None, None, None


def newest_phonon_results(document: ProjectDocument) -> dict[UUID, Result]:
    """Return the newest phonon result of each job, or a result with no job under its own id.

    Uses the shared bidirectional :func:`newest_results_for_calc_type` lookup
    (matching both ``result.calculation_run_id`` and ``run.result_id``) so
    ranking and orphan-result routing always agree. A result with no mapping
    payload has nothing to show. A naive ``created_at`` from an older project
    is read as UTC.
    """

    by_job, standalone = newest_results_for_calc_type(
        document, QUANTUM_PHONON_CALC_TYPE, require_mapping_data=True
    )
    return {**by_job, **{result.id: result for result in standalone}}


def _clean_float(value: float, digits: int = 7) -> float:
    rounded = round(float(value), digits)
    return 0.0 if abs(rounded) == 0.0 else rounded


def _wrap_and_round_fractional(value: float, digits: int = 7) -> float:
    wrapped = float(value) % 1.0
    rounded = round(wrapped, digits)
    if rounded >= 1.0 or abs(rounded) == 0.0:
        return 0.0
    return rounded


def structure_geometry_fingerprint(structure: Structure) -> str:
    """Return a deterministic geometry digest of ``structure`` (lattice, species, wrapped coordinates)."""

    lattice = [
        [_clean_float(component, 7) for component in row]
        for row in np.asarray(structure.lattice_vectors, dtype=float).tolist()
    ]
    species = [str(symbol) for symbol in structure.species]
    positions: list[list[float]] = []
    for coords in structure.fractional_positions:
        positions.append([_wrap_and_round_fractional(float(component), 7) for component in coords])
    return input_fingerprint("structure_geometry_v1", lattice, species, positions)


def _structures_match_geometry(
    struct_a: Structure,
    struct_b: Structure,
    *,
    lattice_tol_ang: float = 1e-3,
    position_tol_ang: float = 1e-4,
) -> bool:
    """Return whether two structures represent the same periodic geometry (permutation-invariant)."""

    from scipy.optimize import linear_sum_assignment

    if (
        len(struct_a.species) != len(struct_b.species)
        or len(struct_a.fractional_positions) != len(struct_a.species)
        or len(struct_b.fractional_positions) != len(struct_b.species)
        or not struct_a.species
    ):
        return False
    if Counter(struct_a.species) != Counter(struct_b.species):
        return False
    lat_a = np.asarray(struct_a.lattice_vectors, dtype=float)
    lat_b = np.asarray(struct_b.lattice_vectors, dtype=float)
    if (
        lat_a.shape != (3, 3)
        or lat_b.shape != (3, 3)
        or not np.all(np.isfinite(lat_a))
        or not np.all(np.isfinite(lat_b))
        or not np.allclose(lat_a, lat_b, atol=lattice_tol_ang)
    ):
        return False
    pos_a = np.asarray(struct_a.fractional_positions, dtype=float)
    pos_b = np.asarray(struct_b.fractional_positions, dtype=float)
    if not np.all(np.isfinite(pos_a)) or not np.all(np.isfinite(pos_b)):
        return False

    by_species_a: dict[str, list[int]] = {}
    by_species_b: dict[str, list[int]] = {}
    for idx, symbol in enumerate(struct_a.species):
        by_species_a.setdefault(str(symbol), []).append(idx)
    for idx, symbol in enumerate(struct_b.species):
        by_species_b.setdefault(str(symbol), []).append(idx)
    if set(by_species_a) != set(by_species_b):
        return False

    for symbol, idx_a in by_species_a.items():
        idx_b = by_species_b[symbol]
        if len(idx_a) != len(idx_b):
            return False
        dist = nearest_image_distance_matrix(pos_a[idx_a], pos_b[idx_b], lat_a)
        row_ind, col_ind = linear_sum_assignment(dist)
        if float(np.max(dist[row_ind, col_ind])) > position_tol_ang:
            return False
    return True


def _structures_match_by_host_symmetry(
    host: Structure | None,
    candidate_struct: Structure,
    band_struct: Structure,
    *,
    lattice_tol_ang: float = 1e-3,
    position_tol_ang: float = 1e-3,
    charge_state: str | None,
) -> bool:
    """Return whether an operation of the hop symmetry for ``charge_state`` maps ``candidate_struct`` onto ``band_struct``."""

    if host is None or not host.lattice_vectors or not host.species:
        return False
    if Counter(candidate_struct.species) != Counter(band_struct.species):
        return False
    host_lat = np.asarray(host.lattice_vectors, dtype=float)
    cand_lat = np.asarray(candidate_struct.lattice_vectors, dtype=float)
    band_lat = np.asarray(band_struct.lattice_vectors, dtype=float)
    if (
        host_lat.shape != (3, 3)
        or cand_lat.shape != (3, 3)
        or band_lat.shape != (3, 3)
        or abs(float(np.linalg.det(host_lat))) < 1e-12
        or not np.allclose(cand_lat, band_lat, atol=lattice_tol_ang)
    ):
        return False
    matrix = np.rint(cand_lat @ np.linalg.inv(host_lat)).astype(int)
    if float(np.linalg.det(matrix.astype(float))) <= 1e-6:
        return False
    if not np.allclose(matrix @ host_lat, cand_lat, atol=lattice_tol_ang):
        return False

    try:
        symmetry = hop_symmetry_operations(
            host,
            candidate_struct,
            symprec=SYMMETRY_TOLERANCE_ANG,
            charge_state=charge_state,
        )
    except Exception:  # noqa: BLE001
        return False
    if symmetry is None:
        return False
    rotations, translations = symmetry.operations
    if len(rotations) == 0:
        return False

    cand_muon_idx = [i for i, sp in enumerate(candidate_struct.species) if sp == "H:mu"]
    band_muon_idx = [i for i, sp in enumerate(band_struct.species) if sp == "H:mu"]
    if len(cand_muon_idx) != 1 or len(band_muon_idx) != 1:
        return False

    cand_frac = np.asarray(candidate_struct.fractional_positions, dtype=float)
    band_frac = np.asarray(band_struct.fractional_positions, dtype=float)
    mu_cand = cand_frac[cand_muon_idx[0]]
    mu_band = band_frac[band_muon_idx[0]].reshape(1, 3)

    rot_arr = np.asarray(rotations, dtype=float)
    trans_arr = np.asarray(translations, dtype=float)
    mu_images = np.einsum("nij,j->ni", rot_arr, mu_cand) + trans_arr
    mu_dists = nearest_image_distance_matrix(mu_images, mu_band, cand_lat)[:, 0]
    matching_ops = np.flatnonzero(mu_dists <= position_tol_ang)
    for op_idx in matching_ops:
        rot = rot_arr[op_idx]
        trans = trans_arr[op_idx]
        transformed_frac = (cand_frac @ rot.T + trans) % 1.0
        transformed_struct = replace(
            candidate_struct,
            fractional_positions=[[float(c) for c in row] for row in transformed_frac.tolist()],
        )
        if _structures_match_geometry(
            transformed_struct,
            band_struct,
            lattice_tol_ang=lattice_tol_ang,
            position_tol_ang=position_tol_ang,
        ):
            return True
    return False


def _without_host_drift(host: Structure | None, structure: Structure) -> Structure:
    """``structure`` with its cell's rigid host drift against ``host`` taken out."""

    if host is None or not host.species:
        return structure
    drift = cell_host_drift(host, structure)
    if not np.any(drift):
        return structure
    positions = np.asarray(structure.fractional_positions, dtype=float) - drift
    return replace(
        structure, fractional_positions=[[float(c) for c in row] for row in positions.tolist()]
    )


def _structures_match_in_host_frame(
    host: Structure | None,
    reference: Structure,
    other: Structure,
    *,
    charge_state: str | None,
) -> bool:
    """Whether ``other`` is ``reference`` or a hop-symmetry image of it, as given or with drift taken out.

    Structures that match as given still match. Otherwise each structure's rigid
    host drift against ``host`` is removed and they are compared again, so a band
    image from cells that drifted differently from ``reference`` still matches it.
    """

    if _structures_match_geometry(other, reference) or _structures_match_by_host_symmetry(
        host, reference, other, charge_state=charge_state
    ):
        return True
    reference = _without_host_drift(host, reference)
    other = _without_host_drift(host, other)
    return _structures_match_geometry(other, reference) or _structures_match_by_host_symmetry(
        host, reference, other, charge_state=charge_state
    )


def structure_from_transition_state_image(
    image: TransitionStateImage,
    *,
    label: str = "NEB peak",
    origin: str = "neb_peak",
    parent_structure_id: UUID | None = None,
) -> Structure:
    """Convert one parsed CASTEP ``.ts`` image into a :class:`Structure`."""

    lattice = np.asarray(image.lattice_vectors, dtype=float)
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise ValueError("Transition-state image must define a finite 3x3 lattice.")
    if abs(float(np.linalg.det(lattice))) < 1e-12:
        raise ValueError("Transition-state image lattice is singular.")
    cartesian = np.asarray(image.cartesian_positions, dtype=float)
    if cartesian.ndim != 2 or cartesian.shape[1] != 3 or len(image.species) != cartesian.shape[0]:
        raise ValueError("Transition-state image species and positions must have matching lengths.")
    if not np.all(np.isfinite(cartesian)):
        raise ValueError("Transition-state image contains non-finite coordinates.")
    fractional = cartesian @ np.linalg.inv(lattice)
    wrapped_positions = [
        [float(component) for component in wrap_fractional(row, snap_tolerance=1e-9)]
        for row in fractional
    ]
    return Structure(
        label=label,
        lattice_vectors=[[float(component) for component in row] for row in lattice.tolist()],
        species=[str(symbol) for symbol in image.species],
        fractional_positions=wrapped_positions,
        origin=origin,
        parent_structure_id=parent_structure_id,
    )


def strict_interior_neb_peak(
    images: Sequence[TransitionStateImage],
) -> tuple[int, TransitionStateImage]:
    """Return ``(index, image)`` for a strict interior NEB maximum, else raise ``ValueError``.

    Requires at least three images and an interior index ``0 < i_max < len(images) - 1``
    whose energy strictly exceeds both endpoints.
    """

    if len(images) < 3:
        raise ValueError(
            "Promoting an NEB peak requires at least 3 parsed transition-state images."
        )
    energies: list[float] = []
    for image in images:
        energy = float(image.energy)
        if not math.isfinite(energy):
            raise ValueError("NEB transition-state images contain a non-finite energy.")
        energies.append(energy)
    endpoint_max = max(energies[0], energies[-1])
    interior_indices = range(1, len(energies) - 1)
    peak_index = max(interior_indices, key=lambda idx: energies[idx])
    if energies[peak_index] <= endpoint_max:
        raise ValueError(
            "NEB path has no strict interior energy maximum; the highest energy lies at an endpoint."
        )
    return peak_index, images[peak_index]


def is_converged_neb_peak(site: MuonSite, charge_state: str | None, fingerprint: str) -> bool:
    """Return whether a geometry of ``site`` is the converged NEB peak it was saved from.

    The evidence is checked once, when the peak is saved
    (:func:`~mufinder.services.stopping_sites.promote_neb_peak_to_transition_state`).
    It holds for that charge state and geometry only, so an edit or a nudge ends it.
    """

    ts_meta = site.properties.get("transition_state")
    peak = ts_meta.get(CONVERGED_NEB_PEAK_META) if isinstance(ts_meta, Mapping) else None
    return (
        isinstance(peak, Mapping)
        and peak.get("charge_state") == charge_state
        and peak.get("geometry_fingerprint") == fingerprint
    )


def neb_peak_force_tolerance(
    site: MuonSite, charge_state: str | None, fingerprint: str
) -> float | None:
    """Return the force tolerance (eV/Å) ``site``'s converged NEB peak reached, when recorded."""

    if not is_converged_neb_peak(site, charge_state, fingerprint):
        return None
    peak = site.properties["transition_state"][CONVERGED_NEB_PEAK_META]
    tolerance = parse_numeric(peak.get("force_tolerance_eV_per_A"))
    if tolerance is None or not math.isfinite(tolerance) or tolerance <= 0.0:
        return None
    return float(tolerance)


def phonon_source_charge_state(candidate: PhononSourceCandidate) -> str | None:
    """Return the canonical charge state of a relaxed or unrelaxed phonon source."""

    if isinstance(candidate, UnrelaxedTransitionStateSource):
        return canonical_charge_state(candidate.charge_state)
    return charge_state_for_job(candidate.job)


def phonon_source_is_transition_state(candidate: PhononSourceCandidate) -> bool:
    """Return whether ``candidate`` represents a transition-state site in its charge state."""

    if isinstance(candidate, UnrelaxedTransitionStateSource):
        return True
    return is_transition_state_for_charge(candidate.site, charge_state_for_job(candidate.job))


def phonon_source_geometry_fingerprint(candidate: PhononSourceCandidate) -> str:
    """Return the geometry fingerprint binding a phonon job to ``candidate``."""

    if isinstance(candidate, UnrelaxedTransitionStateSource):
        return candidate.geometry_fingerprint
    return structure_geometry_fingerprint(candidate.structure)


def site_charge_state_relaxation_jobs(document: ProjectDocument) -> dict[UUID, dict[str, Job]]:
    """Return each site's completed muon-relaxation job per charge state.

    Read from the muon-relaxation rows bound to a site: a start relaxed as both
    a positive muon and muonium has one completed job in each charge state,
    while the site's own link records only one of them. The first completed
    job in document order wins when several rows relax a site in the same
    charge state.
    """

    jobs: dict[UUID, dict[str, Job]] = {}
    for definition in definitions_for_stage(
        document,
        WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
    ):
        for _label, _row_charge_state, site_id, job in muon_relaxation_row_jobs(
            document, definition
        ):
            charge_state = charge_state_for_job(job)
            if (
                site_id is None
                or job is None
                or charge_state is None
                or job.status != JobStatus.COMPLETED
            ):
                continue
            jobs.setdefault(site_id, {}).setdefault(charge_state, job)
    return jobs


def _result_and_structure_for_run(
    document: ProjectDocument, run: CalculationRun | None
) -> tuple[Result | None, Structure | None]:
    result = (
        document.results.get(run.result_id)
        if run is not None and run.result_id is not None
        else None
    )
    if result is None or not result.derived_structure_ids:
        return result, None
    return result, document.structures.get(result.derived_structure_ids[0])


def conflicted_relaxation_jobs_by_site_charge(
    document: ProjectDocument | None,
    *,
    latest_runs: Mapping[UUID, CalculationRun] | None = None,
    excluded_job_ids: Collection[UUID] | None = None,
    row_jobs: Mapping[UUID, Mapping[str, Job]] | None = None,
) -> dict[tuple[UUID, str], Job]:
    """Return ``{(site_id, charge_state): job}`` for completed relaxations with output conflicts.

    Checks both the site's own ``relaxation_run_id`` link and the canonical
    second-charge-state row binding from :func:`site_charge_state_relaxation_jobs`
    (preserving the linked-charge-state non-usurpation rule). Callers that
    already indexed ``latest_runs``, ``excluded_job_ids`` or ``row_jobs`` may
    pass them to avoid scanning the document again.
    """

    if document is None or not document.sites:
        return {}
    runs = latest_runs_by_job(document) if latest_runs is None else latest_runs
    if excluded_job_ids is None:
        excluded: set[UUID] | frozenset[UUID] = {
            job_id
            for ids in conflicting_relaxation_outputs(document, latest_runs=runs).values()
            for job_id in ids
        }
    elif isinstance(excluded_job_ids, (set, frozenset)):
        excluded = excluded_job_ids
    else:
        excluded = frozenset(excluded_job_ids)
    if not excluded:
        return {}
    rows = site_charge_state_relaxation_jobs(document) if row_jobs is None else row_jobs
    conflicted: dict[tuple[UUID, str], Job] = {}
    for site in document.sites.values():
        run = (
            document.runs.get(site.relaxation_run_id)
            if site.relaxation_run_id is not None
            else None
        )
        job = document.jobs.get(run.job_id) if run is not None and run.job_id is not None else None
        linked_charge_state = charge_state_for_job(job)
        if (
            run is not None
            and job is not None
            and run.status == JobStatus.COMPLETED
            and job.status == JobStatus.COMPLETED
            and job.id in excluded
            and linked_charge_state is not None
        ):
            conflicted[(site.id, linked_charge_state)] = job
        for charge_state, row_job in rows.get(site.id, {}).items():
            if charge_state == linked_charge_state or (job is not None and row_job.id == job.id):
                continue
            if row_job.id not in excluded:
                continue
            row_run = runs.get(row_job.id)
            if row_run is not None and row_run.status == JobStatus.COMPLETED:
                conflicted.setdefault((site.id, charge_state), row_job)
    return conflicted


def _collect_quantum_source_candidates(
    document: ProjectDocument | None,
    *,
    collect_conflicted: bool = False,
) -> tuple[list[QuantumSourceCandidate], dict[tuple[UUID, str], Job]]:
    if document is None or not document.sites:
        return [], {}
    latest_runs = latest_runs_by_job(document)
    excluded_job_ids = {
        job_id
        for ids in conflicting_relaxation_outputs(document, latest_runs=latest_runs).values()
        for job_id in ids
    }
    row_jobs = site_charge_state_relaxation_jobs(document)
    candidates: list[QuantumSourceCandidate] = []
    for site in document.sites.values():
        run = (
            document.runs.get(site.relaxation_run_id)
            if site.relaxation_run_id is not None
            else None
        )
        job = document.jobs.get(run.job_id) if run is not None and run.job_id is not None else None
        _linked_result, relaxed_structure = _result_and_structure_for_run(document, run)
        verdict = quantum_source_eligibility(
            site=site,
            run=run,
            job=job,
            relaxed_structure=relaxed_structure,
        )
        linked_charge_state = charge_state_for_job(job)
        if (
            verdict.eligible
            and run is not None
            and job is not None
            and job.id not in excluded_job_ids
            and relaxed_structure is not None
        ):
            candidates.append(
                QuantumSourceCandidate(
                    key=quantum_source_key(document, site, job),
                    site=site,
                    run=run,
                    job=job,
                    structure=relaxed_structure,
                    total_energy_eV=site.total_energy_eV,
                )
            )
        for charge_state, row_job in row_jobs.get(site.id, {}).items():
            if (
                charge_state == linked_charge_state
                or row_job.id in excluded_job_ids
                or (job is not None and row_job.id == job.id)
            ):
                continue
            row_run = latest_runs.get(row_job.id)
            row_result, row_structure = _result_and_structure_for_run(document, row_run)
            verdict = quantum_source_eligibility(
                site=site,
                run=row_run,
                job=row_job,
                relaxed_structure=row_structure,
                site_link=False,
            )
            if not verdict.eligible or row_run is None or row_structure is None:
                continue
            candidates.append(
                QuantumSourceCandidate(
                    key=quantum_source_key(document, site, row_job),
                    site=site,
                    run=row_run,
                    job=row_job,
                    structure=row_structure,
                    total_energy_eV=(
                        None if row_result is None else extract_total_energy(row_result.data)
                    ),
                )
            )
    relative = quantum_source_relative_energies(candidates)

    def order(item: QuantumSourceCandidate) -> tuple[object, ...]:
        energy = relative.get(item.key)
        charge_state = charge_state_for_job(item.job) or ""
        return (charge_state, energy is None, energy or 0.0, item.site.label)

    conflicted = (
        conflicted_relaxation_jobs_by_site_charge(
            document,
            latest_runs=latest_runs,
            excluded_job_ids=excluded_job_ids,
            row_jobs=row_jobs,
        )
        if collect_conflicted
        else {}
    )
    return sorted(candidates, key=order), conflicted


def eligible_quantum_source_candidates(
    document: ProjectDocument | None,
) -> list[QuantumSourceCandidate]:
    """Return every relaxed muon site, per charge state, that can seed a quantum-corrections row.

    A site qualifies through the relaxation its own link records, and through
    the latest run of each completed muon-relaxation job of another charge
    state bound to it by a muon-relaxation row (see
    :func:`site_charge_state_relaxation_jobs`), when
    :func:`~mufinder.workflow.quantum.quantum_source_eligibility` accepts it,
    the job is not excluded by
    :func:`~mufinder.services.job_paths.conflicting_relaxation_outputs`, and
    the relaxation run, job and first derived structure all exist. Candidates
    are ordered by charge state, then relative energy within their comparable
    group (sources without an energy last), then site label.
    """

    candidates, _conflicted = _collect_quantum_source_candidates(document)
    return candidates


def _parsed_int_supercell_matrix(raw: object) -> tuple[tuple[int, int, int], ...] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    rows: list[tuple[int, int, int]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return None
        parsed_row: list[int] = []
        for value in row:
            if isinstance(value, bool):
                return None
            try:
                as_int = int(value)
                if float(value) != float(as_int):
                    return None
            except (TypeError, ValueError):
                return None
            parsed_row.append(as_int)
        rows.append((parsed_row[0], parsed_row[1], parsed_row[2]))
    matrix = np.asarray(rows, dtype=float)
    if float(np.linalg.det(matrix)) <= 1e-6:
        return None
    return tuple(rows)


_IDENTITY_SUPERCELL: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
)


def _is_identity_matrix(matrix: tuple[tuple[int, int, int], ...] | None) -> bool:
    return matrix is None or matrix == _IDENTITY_SUPERCELL


def _effective_host_spins(structure: Structure) -> list[float] | None:
    """Return validated per-atom spins for ``structure``, honouring zeroed ``supercell_asset``."""

    collinear = collinear_spins_from_structure(structure)
    if collinear is not None:
        return [float(value) for value in collinear] if has_nonzero_spins(collinear) else None
    if isinstance(structure.properties.get("supercell_asset"), dict):
        return None
    fallback = atomic_spins_from_structure(structure)
    if (
        fallback is not None
        and len(fallback) == len(structure.species)
        and has_nonzero_spins(fallback)
    ):
        return [float(value) for value in fallback]
    return None


def _seed_species_key(label: str, *, preserve_split_tags: bool) -> str:
    text = str(label).strip()
    if preserve_split_tags and ":" in text:
        head, tail = text.split(":", 1)
        element = species_element_symbol(head)
        prefix = element.casefold() if element is not None else head.strip().casefold()
        return f"{prefix}:{tail.strip().casefold()}"
    element = species_element_symbol(text)
    return element.casefold() if element is not None else text.casefold()


def _attach_host_spins_to_seed_structure(
    target_seed: Structure,
    host: Structure | None,
    stored_matrix: tuple[tuple[int, int, int], ...] | None,
) -> Structure:
    """Propagate magnetic host spins onto a spinless ``seed_structure`` by minimum-image pairing.

    CASTEP ``.ts`` files omit atomic spins and group atoms by species, so
    promoted NEB peaks carry ``properties={}``. Mapping expanded host spins
    geometrically onto ``target_seed`` preserves its exact atom order (keeping
    ``structure_geometry_fingerprint`` invariant) while assigning each host
    sublattice its true moment and ``0.0`` to the muon.
    """

    if host is None:
        return target_seed
    # Preserve any nonzero spins already carried by target_seed, or explicitly zeroed supercell_assets.
    seed_collinear = collinear_spins_from_structure(target_seed)
    if seed_collinear is not None:
        if has_nonzero_spins(seed_collinear) or isinstance(
            target_seed.properties.get("supercell_asset"), dict
        ):
            return target_seed
    elif not isinstance(target_seed.properties.get("supercell_asset"), dict):
        seed_fallback = atomic_spins_from_structure(target_seed)
        if seed_fallback is not None and has_nonzero_spins(seed_fallback):
            return target_seed

    host_spins = _effective_host_spins(host)
    if host_spins is None:
        return target_seed
    if len(target_seed.species) != len(target_seed.fractional_positions):
        return target_seed

    host_lat = np.asarray(host.lattice_vectors, dtype=float)
    seed_lat = np.asarray(target_seed.lattice_vectors, dtype=float)
    if host_lat.shape != (3, 3) or seed_lat.shape != (3, 3):
        return target_seed

    matrix_int: tuple[tuple[int, int, int], ...] | None = None
    if stored_matrix is not None:
        cand = np.asarray(stored_matrix, dtype=float)
        if np.allclose(cand @ host_lat, seed_lat, atol=1e-3):
            matrix_int = stored_matrix
    if matrix_int is None:
        try:
            cand_float = np.rint(seed_lat @ np.linalg.inv(host_lat))
        except np.linalg.LinAlgError:
            return target_seed
        det = int(round(float(np.linalg.det(cand_float))))
        if det > 0 and np.allclose(cand_float @ host_lat, seed_lat, atol=1e-3):
            matrix_int = tuple(
                tuple(int(v) for v in row) for row in cand_float.astype(int).tolist()
            )
    if matrix_int is None:
        return target_seed

    if _is_identity_matrix(matrix_int):
        base = host
        expanded_host_spins = list(host_spins)
    else:
        try:
            base, expanded_spins = build_supercell_structure(
                host,
                [list(row) for row in matrix_int],
                atomic_spins=host_spins,
                propagation_vector=propagation_vector_from_structure(host),
            )
        except (ValueError, KeyError):
            return target_seed
        expanded_host_spins = [float(value) for value in expanded_spins]
    if not has_nonzero_spins(expanded_host_spins):
        return target_seed

    muon_indices = [idx for idx, sp in enumerate(target_seed.species) if is_muon_label(sp)]
    host_indices = [idx for idx in range(len(target_seed.species)) if idx not in muon_indices]
    if not host_indices or len(host_indices) != len(base.species):
        return target_seed

    seed_host_keys = [
        _seed_species_key(target_seed.species[idx], preserve_split_tags=True)
        for idx in host_indices
    ]
    base_keys = [_seed_species_key(sp, preserve_split_tags=True) for sp in base.species]
    if Counter(seed_host_keys) != Counter(base_keys):
        seed_host_keys = [
            _seed_species_key(target_seed.species[idx], preserve_split_tags=False)
            for idx in host_indices
        ]
        base_keys = [_seed_species_key(sp, preserve_split_tags=False) for sp in base.species]
        if Counter(seed_host_keys) != Counter(base_keys):
            return target_seed

    seed_host_positions = np.asarray(
        [target_seed.fractional_positions[idx] for idx in host_indices], dtype=float
    ).reshape(-1, 3)
    base_positions = np.asarray(base.fractional_positions, dtype=float).reshape(-1, 3)
    base_lat = np.asarray(base.lattice_vectors, dtype=float)
    seed_for_base, _shift = pair_seed_host_ions_to_base(
        seed_host_positions,
        seed_host_keys,
        base_positions,
        base_keys,
        base_lat,
    )

    mapped_spins = [0.0] * len(target_seed.species)
    for base_idx, seed_local_idx in enumerate(seed_for_base):
        mapped_spins[host_indices[seed_local_idx]] = float(expanded_host_spins[base_idx])
    return replace(
        target_seed,
        properties={**dict(target_seed.properties), "atomic_spins": mapped_spins},
    )


def _unrelaxed_transition_state_structure(
    document: ProjectDocument,
    site: MuonSite,
    charge_state: str | None = None,
) -> tuple[Structure | None, UUID | None, tuple[tuple[int, int, int], ...] | None]:
    ts_meta = site.properties.get("transition_state")
    base_meta = dict(ts_meta) if isinstance(ts_meta, Mapping) else {}
    by_charge = base_meta.get("by_charge")
    if charge_state is not None and isinstance(by_charge, Mapping):
        per_charge = by_charge.get(charge_state)
        meta: Mapping[str, object] = (
            {**base_meta, **per_charge} if isinstance(per_charge, Mapping) else base_meta
        )
    else:
        meta = base_meta
    stored_matrix = _parsed_int_supercell_matrix(meta.get("supercell_matrix"))
    host = (
        document.structures.get(site.source_structure_id)
        if site.source_structure_id is not None
        else None
    ) or active_host_structure(document)

    seed_id = uuid_from_source(meta, "seed_structure_id")
    seed_structure = document.structures.get(seed_id) if seed_id is not None else None
    if seed_structure is not None and "H:mu" in seed_structure.species:
        target_seed = seed_structure
        seed_site_frac = float_triplet_or_none(meta.get("seed_site_fractional"))
        # Only compare against site coordinates when no other charge state holds
        # site.relaxation_run_id; otherwise seed_structure already holds this charge state's geometry.
        current_site_frac = (
            float_triplet_or_none(site.initial_fractional_position)
            if site.relaxation_run_id is None
            else None
        )
        if seed_site_frac is not None and current_site_frac is not None:
            delta_host = np.asarray(current_site_frac, dtype=float) - np.asarray(
                seed_site_frac, dtype=float
            )
            delta_host = delta_host - np.round(delta_host)
            if float(np.max(np.abs(delta_host))) > 1e-7:
                # Coordinates on MuonSite changed since seed_structure was attached;
                # reflect that shift on the H:mu atom so geometry_fingerprint invalidates.
                matrix_arr: np.ndarray | None = (
                    np.asarray(stored_matrix, dtype=float) if stored_matrix is not None else None
                )
                if matrix_arr is None and host is not None:
                    host_lat = np.asarray(host.lattice_vectors, dtype=float)
                    seed_lat = np.asarray(seed_structure.lattice_vectors, dtype=float)
                    if host_lat.shape == (3, 3) and seed_lat.shape == (3, 3):
                        cand_mat = np.rint(seed_lat @ np.linalg.inv(host_lat))
                        if np.allclose(cand_mat @ host_lat, seed_lat, atol=1e-4):
                            matrix_arr = cand_mat
                if matrix_arr is None:
                    matrix_arr = np.eye(3, dtype=float)
                delta_super = delta_host @ np.linalg.inv(matrix_arr)
                muon_indices = [
                    idx for idx, sp in enumerate(seed_structure.species) if sp == "H:mu"
                ]
                if len(muon_indices) == 1:
                    muon_idx = muon_indices[0]
                    updated_positions = [
                        [float(c) for c in row] for row in seed_structure.fractional_positions
                    ]
                    shifted = wrap_fractional(
                        np.asarray(updated_positions[muon_idx], dtype=float) + delta_super,
                        snap_tolerance=1e-9,
                    )
                    updated_positions[muon_idx] = [
                        float(shifted[0]),
                        float(shifted[1]),
                        float(shifted[2]),
                    ]
                    target_seed = replace(seed_structure, fractional_positions=updated_positions)
        target_seed = _attach_host_spins_to_seed_structure(target_seed, host, stored_matrix)
        return target_seed, seed_structure.id, stored_matrix

    if host is None:
        return None, None, stored_matrix
    per_charge_map = (
        by_charge.get(charge_state)
        if charge_state is not None and isinstance(by_charge, Mapping)
        else None
    )
    if site.relaxation_run_id is not None:
        # Another charge state owns site.relaxation_run_id / relaxed_fractional_position;
        # never pull its relaxed coordinates into this unrelaxed transition state.
        site_frac = float_triplet_or_none(
            meta.get("seed_site_fractional")
        ) or float_triplet_or_none(site.initial_fractional_position)
    elif isinstance(per_charge_map, Mapping):
        site_frac = float_triplet_or_none(
            per_charge_map.get("seed_site_fractional")
        ) or float_triplet_or_none(site.initial_fractional_position)
    else:
        site_frac = float_triplet_or_none(site.initial_fractional_position)
    if site_frac is None:
        return None, None, stored_matrix
    effective_host_spins = _effective_host_spins(host)
    if not _is_identity_matrix(stored_matrix):
        assert stored_matrix is not None
        try:
            base, expanded_spins = build_supercell_structure(
                host,
                [list(row) for row in stored_matrix],
                atomic_spins=effective_host_spins,
                propagation_vector=propagation_vector_from_structure(host),
            )
        except (ValueError, KeyError):
            return None, None, stored_matrix
        base_spins = (
            [float(value) for value in expanded_spins]
            if effective_host_spins is not None and has_nonzero_spins(expanded_spins)
            else None
        )
        raw_super_frac = float_triplet_or_none(
            (
                per_charge_map.get("supercell_fractional_position")
                if isinstance(per_charge_map, Mapping)
                else None
            )
            or meta.get("supercell_fractional_position")
        )
        use_super_frac = False
        if raw_super_frac is not None:
            folded = np.asarray(
                wrap_fractional(
                    np.asarray(raw_super_frac, dtype=float)
                    @ np.asarray(stored_matrix, dtype=float),
                    snap_tolerance=1e-9,
                ),
                dtype=float,
            )
            site_wrapped = np.asarray(
                wrap_fractional(np.asarray(site_frac, dtype=float), snap_tolerance=1e-9),
                dtype=float,
            )
            diff = folded - site_wrapped
            diff = diff - np.round(diff)
            use_super_frac = float(np.max(np.abs(diff))) <= 1e-5
        if use_super_frac and raw_super_frac is not None:
            muon_super = wrap_fractional(
                np.asarray(raw_super_frac, dtype=float), snap_tolerance=1e-9
            )
        else:
            muon_super = wrap_fractional(
                np.asarray(site_frac, dtype=float)
                @ np.linalg.inv(np.asarray(stored_matrix, dtype=float)),
                snap_tolerance=1e-9,
            )
    else:
        base = host
        base_spins = effective_host_spins
        muon_super = wrap_fractional(np.asarray(site_frac, dtype=float), snap_tolerance=1e-9)
    species = [*base.species, "H:mu"]
    positions = [[float(c) for c in row] for row in base.fractional_positions]
    positions.append([float(muon_super[0]), float(muon_super[1]), float(muon_super[2])])
    built_properties: dict[str, object] = (
        {"atomic_spins": [*base_spins, 0.0]} if base_spins is not None else {}
    )
    built = Structure(
        id=base.id,
        label=f"{site.label} (unrelaxed transition state)"
        if site.label
        else "Unrelaxed transition state",
        lattice_vectors=[[float(c) for c in row] for row in base.lattice_vectors],
        species=species,
        fractional_positions=positions,
        origin="transition_state_unrelaxed",
        parent_structure_id=host.id,
        properties=built_properties,
    )
    return built, None, stored_matrix


def site_geometry_is_converged_neb_peak(
    document: ProjectDocument, site: MuonSite, charge_state: str
) -> bool:
    """Return whether ``site``, unrelaxed in ``charge_state``, still holds its converged NEB peak."""

    ts_meta = site.properties.get("transition_state")
    if not isinstance(ts_meta, Mapping) or CONVERGED_NEB_PEAK_META not in ts_meta:
        return False
    structure = _unrelaxed_transition_state_structure(document, site, charge_state)[0]
    return structure is not None and is_converged_neb_peak(
        site, charge_state, structure_geometry_fingerprint(structure)
    )


def eligible_phonon_source_candidates(
    document: ProjectDocument | None,
    *,
    include_unrelaxed_transition_states: bool = True,
) -> list[PhononSourceCandidate]:
    """Return phonon-eligible sources, optionally including unrelaxed transition states.

    Unlike :func:`eligible_quantum_source_candidates` (which stays strictly
    relaxed-only for all existing callers), this opt-in query also returns
    :class:`UnrelaxedTransitionStateSource` entries for transition-state sites
    that have not yet completed a relaxation in a charge state. A site whose
    completed relaxation in a charge state is disqualified by
    :func:`~mufinder.services.job_paths.conflicting_relaxation_outputs` does
    not fall back to an unrelaxed source in that charge state.
    """

    relaxed, conflicted_by_site_charge = _collect_quantum_source_candidates(
        document, collect_conflicted=include_unrelaxed_transition_states
    )
    if document is None or not include_unrelaxed_transition_states:
        return list(relaxed)

    relaxed_keys = {candidate.key for candidate in relaxed}
    relaxed_site_charges = {
        (candidate.site.id, charge_state_for_job(candidate.job)) for candidate in relaxed
    }
    conflicted_keys = {
        site_source_key_for_charge(document, document.sites[site_id], charge_state)
        for site_id, charge_state in conflicted_by_site_charge
        if site_id in document.sites
    }
    unrelaxed: list[UnrelaxedTransitionStateSource] = []
    for site in document.sites.values():
        for charge_state in site_transition_state_charges(site):
            if (site.id, charge_state) in relaxed_site_charges or (
                site.id,
                charge_state,
            ) in conflicted_by_site_charge:
                continue
            key = site_source_key_for_charge(document, site, charge_state)
            if key in relaxed_keys or key in conflicted_keys:
                continue
            structure, seed_structure_id, supercell_matrix = _unrelaxed_transition_state_structure(
                document, site, charge_state
            )
            if structure is None:
                continue
            fingerprint = structure_geometry_fingerprint(structure)
            unrelaxed.append(
                UnrelaxedTransitionStateSource(
                    key=key,
                    site=site,
                    charge_state=charge_state,
                    structure=structure,
                    geometry_fingerprint=fingerprint,
                    seed_structure_id=seed_structure_id,
                    supercell_matrix=supercell_matrix,
                    is_converged_neb_peak=is_converged_neb_peak(site, charge_state, fingerprint),
                    neb_force_tolerance_eV_per_A=neb_peak_force_tolerance(
                        site, charge_state, fingerprint
                    ),
                )
            )

    unrelaxed.sort(key=lambda item: (item.charge_state, item.site.label.casefold(), item.key))
    combined: list[PhononSourceCandidate] = [*relaxed, *unrelaxed]
    relative = quantum_source_relative_energies(relaxed)

    def order(item: PhononSourceCandidate) -> tuple[object, ...]:
        if isinstance(item, UnrelaxedTransitionStateSource):
            return (item.charge_state, True, True, 0.0, item.site.label.casefold(), item.key)
        energy = relative.get(item.key)
        charge_state = charge_state_for_job(item.job) or ""
        return (charge_state, False, energy is None, energy or 0.0, item.site.label, item.key)

    return sorted(combined, key=order)


def phonon_source_candidate_by_key(
    document: ProjectDocument | None,
    key: str,
    *,
    include_unrelaxed_transition_states: bool = True,
) -> PhononSourceCandidate | None:
    """Return the phonon source candidate with ``key``, or ``None``."""

    for candidate in eligible_phonon_source_candidates(
        document,
        include_unrelaxed_transition_states=include_unrelaxed_transition_states,
    ):
        if candidate.key == key:
            return candidate
    return None


def quantum_source_relative_energies(
    candidates: Iterable[PhononSourceCandidate],
) -> dict[str, float | None]:
    """Return each relaxed source's energy relative to its comparable equilibrium minimum.

    ``QuantumSourceCandidate.total_energy_eV`` holds the relaxation's absolute
    final total energy, which is only comparable between relaxations of the same cell in the
    same charge state. Equilibrium stopping sites are grouped by charge state and cell
    composition and reported relative to the lowest-energy equilibrium stopping site in
    their group. Relaxed transition states never set the equilibrium zero; each is
    reported relative to its group's equilibrium minimum (or ``None`` when no comparable
    equilibrium site exists). Unrelaxed sources always map to ``None``.
    """

    candidate_list = list(candidates)
    equilibrium_items = {
        candidate.key: (quantum_source_energy_group(candidate), candidate.total_energy_eV)
        for candidate in candidate_list
        if isinstance(candidate, QuantumSourceCandidate)
        and not phonon_source_is_transition_state(candidate)
    }
    eq_relative = grouped_relative_energies(equilibrium_items)
    eq_minimums: dict[object, float] = {}
    for group, energy in equilibrium_items.values():
        if energy is None or not math.isfinite(float(energy)):
            continue
        value = float(energy)
        current = eq_minimums.get(group)
        if current is None or value < current:
            eq_minimums[group] = value

    result: dict[str, float | None] = {}
    for candidate in candidate_list:
        if isinstance(candidate, UnrelaxedTransitionStateSource):
            result[candidate.key] = None
            continue
        if not phonon_source_is_transition_state(candidate):
            result[candidate.key] = eq_relative.get(candidate.key)
            continue
        if candidate.total_energy_eV is None or not math.isfinite(float(candidate.total_energy_eV)):
            result[candidate.key] = None
            continue
        group_min = eq_minimums.get(quantum_source_energy_group(candidate))
        result[candidate.key] = (
            float(candidate.total_energy_eV) - group_min if group_min is not None else None
        )
    return result


class PhononZpeSource(Enum):
    """Which geometry or relaxation of a site a phonon job's ZPE came from, so what it may be added to."""

    CURRENT = "current"
    EARLIER = "earlier"
    UNCONFIRMED = "unconfirmed"


def phonon_zpe_source_state(
    candidate: PhononSourceCandidate,
    phonon_job: Job,
    recorded_run_id: object = None,
    *,
    recorded_geometry_fingerprint: object = None,
    result_is_unrelaxed: bool = False,
) -> PhononZpeSource:
    """Return whether a phonon job matches the geometry or relaxation ``candidate`` now points at.

    For an :class:`UnrelaxedTransitionStateSource`, ``recorded_geometry_fingerprint``
    must match ``candidate.geometry_fingerprint`` (and no relaxation run may be
    bound) to be :attr:`PhononZpeSource.CURRENT`. For a relaxed
    :class:`QuantumSourceCandidate`, any unrelaxed pre-screen result or mismatched
    geometry fingerprint is rejected as :attr:`PhononZpeSource.EARLIER`; otherwise
    ``recorded_run_id`` decides, falling back to timestamps only where they prove
    the answer. A naive stamp is read as UTC.
    """

    recorded_run = recorded_run_id.strip() if isinstance(recorded_run_id, str) else ""
    recorded_fp = (
        recorded_geometry_fingerprint.strip()
        if isinstance(recorded_geometry_fingerprint, str)
        else ""
    )

    if isinstance(candidate, UnrelaxedTransitionStateSource):
        if recorded_run:
            return PhononZpeSource.EARLIER
        if recorded_fp:
            return (
                PhononZpeSource.CURRENT
                if recorded_fp == candidate.geometry_fingerprint
                else PhononZpeSource.EARLIER
            )
        return PhononZpeSource.UNCONFIRMED

    if result_is_unrelaxed:
        return PhononZpeSource.EARLIER
    if recorded_fp and recorded_fp != structure_geometry_fingerprint(candidate.structure):
        return PhononZpeSource.EARLIER
    if recorded_run:
        return (
            PhononZpeSource.CURRENT
            if recorded_run == str(candidate.run.id)
            else PhononZpeSource.EARLIER
        )
    relaxed_at = candidate.run.completed_at or candidate.job.completed_at
    if relaxed_at is None:
        return PhononZpeSource.UNCONFIRMED
    relaxed = as_aware_utc(relaxed_at)
    if relaxed <= as_aware_utc(phonon_job.created_at):
        return PhononZpeSource.CURRENT
    if phonon_job.submitted_at is not None and relaxed > as_aware_utc(phonon_job.submitted_at):
        return PhononZpeSource.EARLIER
    return PhononZpeSource.UNCONFIRMED


@dataclass(frozen=True, slots=True)
class CorrectedEnergies:
    """Relative zero-point-corrected energies, and whose zero is set by flagged sources.

    ``values`` maps each source key to its ``Δ(E + ZPE)`` energy, ``None`` for a source left
    out or in a group with fewer than two comparable results. ``zero_from_flagged`` holds the
    keys in ranked groups where only flagged sources take part.
    """

    values: dict[str, float | None]
    zero_from_flagged: frozenset[str]


def quantum_source_corrected_relative_energies(
    candidates: Iterable[PhononSourceCandidate],
    muon_zpe_eV_by_key: Mapping[str, float | None],
    flagged_keys: Collection[str] = (),
) -> CorrectedEnergies:
    """Return each equilibrium source's zero-point-corrected energy relative to its comparable minimum.

    The corrected energy is the relaxation's absolute final total energy plus the
    muon ZPE of the source's phonon result. Transition-state sources are excluded
    from equilibrium ground-state zeroing and map to ``None`` here (their ZPE
    remains directly readable from :class:`~mufinder.services.zpe_ranking.ZpeRanking`).
    Only equilibrium sources with both numbers (and a finite sum) take part; a group
    is ranked only once at least two equilibrium sources take part.
    """

    sums: dict[str, tuple[object, float]] = {}
    keys: list[str] = []
    for candidate in candidates:
        keys.append(candidate.key)
        if not isinstance(candidate, QuantumSourceCandidate):
            continue
        if phonon_source_is_transition_state(candidate):
            continue
        zpe = muon_zpe_eV_by_key.get(candidate.key)
        energy = candidate.total_energy_eV
        if energy is None or zpe is None:
            continue
        total = float(energy) + float(zpe)
        if np.isfinite(total):
            sums[candidate.key] = (quantum_source_energy_group(candidate), total)
    group_counts: Counter[object] = Counter(group for group, _total in sums.values())
    # Only groups with at least two comparable results are ranked. Sorting on (flagged, total)
    # makes a flagged source the zero only when its group has no other.
    zeros: dict[object, tuple[bool, float]] = {}
    for key, (group, total) in sums.items():
        if group_counts[group] < 2:
            continue
        rank = (key in flagged_keys, total)
        zeros[group] = min(rank, zeros.get(group, rank))
    return CorrectedEnergies(
        values={
            key: (
                sums[key][1] - zeros[sums[key][0]][1]
                if key in sums and sums[key][0] in zeros
                else None
            )
            for key in keys
        },
        zero_from_flagged=frozenset(
            key for key, (group, _t) in sums.items() if group in zeros and zeros[group][0]
        ),
    )


def quantum_source_energy_group(candidate: PhononSourceCandidate) -> object:
    """Return what makes a source's energy comparable: its charge state and cell."""

    composition = tuple(sorted(Counter(candidate.structure.species).items()))
    return (phonon_source_charge_state(candidate), composition)


def quantum_source_candidate_by_key(
    document: ProjectDocument | None,
    key: str,
) -> QuantumSourceCandidate | None:
    """Return the eligible quantum source with ``key``, or ``None``."""

    for candidate in eligible_quantum_source_candidates(document):
        if candidate.key == key:
            return candidate
    return None


def quantum_source_base_label(candidate: PhononSourceCandidate, fallback: str = "site") -> str:
    """Return a source's label before de-duplication.

    The site label, else the relaxation job label, else ``fallback``. A
    relaxation in a charge state other than the site's own link adds the
    charge-state prefix (``"O1_muonium"``), so one site's two charge states
    name their follow-on jobs apart.
    """

    job_label = "" if isinstance(candidate, UnrelaxedTransitionStateSource) else candidate.job.label
    base = str(candidate.site.label or job_label or fallback).strip() or fallback
    if candidate.key != str(candidate.site.id):
        charge_state = phonon_source_charge_state(candidate)
        if charge_state is not None:
            base = f"{base}_{muon_charge_state_prefix(charge_state)}"
    return base


def quantum_source_labels_by_key(candidates: Iterable[PhononSourceCandidate]) -> dict[str, str]:
    """Return a unique display label per source key.

    The base label is :func:`quantum_source_base_label`; repeated base labels
    get ``_2``, ``_3``, … in candidate order.
    """

    labels_by_key: dict[str, str] = {}
    counts: dict[str, int] = {}
    for candidate in candidates:
        base = quantum_source_base_label(candidate)
        count = counts.get(base, 0) + 1
        counts[base] = count
        labels_by_key[candidate.key] = base if count == 1 else f"{base}_{count}"
    return labels_by_key


def quantum_source_label(document: ProjectDocument | None, candidate: PhononSourceCandidate) -> str:
    """Return ``candidate``'s unique display label among the eligible sources."""

    candidates: Sequence[PhononSourceCandidate] = (
        eligible_phonon_source_candidates(document, include_unrelaxed_transition_states=True)
        if isinstance(candidate, UnrelaxedTransitionStateSource)
        else eligible_quantum_source_candidates(document)
    )
    labels = quantum_source_labels_by_key(candidates)
    return labels.get(candidate.key, "site")


_QUANTUM_JOB_MAPPINGS = stage_spec(WorkflowStage.QUANTUM_CORRECTIONS).all_job_mapping_keys


def _definition_binds_quantum_job_for_key(
    definition: CalculationDefinition | None,
    key: str,
) -> bool:
    if definition is None:
        return False
    for mapping_name in _QUANTUM_JOB_MAPPINGS:
        mapping = definition.parameters.get(mapping_name)
        if not isinstance(mapping, Mapping):
            continue
        raw = mapping.get(key)
        if raw is not None and str(raw).strip():
            return True
    return False


def quantum_seed_name_for_key(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    key: str,
) -> str:
    """Return the seed name a quantum-corrections row's phonon job runs under.

    The name recorded in the definition's ``job_seed_names_by_label`` wins.
    Otherwise, when ``definition`` already binds a quantum job to ``key`` with
    no saved seed entry (such as a legacy singlepoint or pre-seed-map phonon
    job), the uncompacted ``job_name("quantum", <label>)`` is returned so its
    existing directory keeps resolving. For new rows with no bound job yet, the
    seed is compacted deterministically via :func:`compact_job_name` to stay
    within the 128-character CASTEP seed limit. Returns ``"quantum"`` when the
    source is no longer eligible.
    """

    mapping = (
        definition.parameters.get("job_seed_names_by_label", {}) if definition is not None else {}
    )
    raw_seed = mapping.get(key) if isinstance(mapping, dict) else None
    if isinstance(raw_seed, str) and raw_seed.strip():
        return raw_seed.strip()
    candidate: PhononSourceCandidate | None = quantum_source_candidate_by_key(document, key)
    if candidate is None:
        candidate = phonon_source_candidate_by_key(
            document, key, include_unrelaxed_transition_states=True
        )
    if candidate is None:
        return "quantum"
    label = quantum_source_label(document, candidate)
    if _definition_binds_quantum_job_for_key(definition, key):
        return job_name("quantum", label)
    return compact_job_name("quantum", label)


def serialize_quantum_sources(
    document: ProjectDocument | None,
    keys: Iterable[str | UUID],
    *,
    include_unrelaxed_transition_states: bool = False,
) -> list[dict[str, object]]:
    """Return the stored ``sources`` entries of the eligible sources ``keys`` name.

    A key is a source key (a bare site id names the site's own relaxation);
    repeated keys are stored once. With ``include_unrelaxed_transition_states``,
    unrelaxed transition-state candidates are serialized alongside relaxed
    stopping sites using ``source_relaxation_run_id = None`` and their geometry
    fingerprint.
    """

    # Read once for the batch: each lookup would otherwise list every candidate again.
    candidates: Sequence[PhononSourceCandidate] = (
        eligible_phonon_source_candidates(document, include_unrelaxed_transition_states=True)
        if include_unrelaxed_transition_states
        else eligible_quantum_source_candidates(document)
    )
    by_key = {candidate.key: candidate for candidate in candidates}
    labels = quantum_source_labels_by_key(candidates)
    serialized: list[dict[str, object]] = []
    for key in dict.fromkeys(str(raw_key) for raw_key in keys):
        candidate = by_key.get(key)
        if candidate is None:
            continue
        if isinstance(candidate, UnrelaxedTransitionStateSource):
            struct_id: UUID | None = None
            if document is not None:
                if (
                    candidate.seed_structure_id is not None
                    and candidate.seed_structure_id in document.structures
                ):
                    struct_id = candidate.seed_structure_id
                elif (
                    candidate.site.source_structure_id is not None
                    and candidate.site.source_structure_id in document.structures
                ):
                    struct_id = candidate.site.source_structure_id
                else:
                    struct_id = document.project.host_structure_id
            serialized.append(
                {
                    "key": candidate.key,
                    "site_id": str(candidate.site.id),
                    "source_relaxation_run_id": None,
                    "source_relaxation_job_id": None,
                    "relaxed_structure_id": str(struct_id) if struct_id is not None else None,
                    "label": labels.get(candidate.key, "site"),
                    "charge_state": candidate.charge_state,
                    "is_unrelaxed_transition_state": True,
                    "geometry_fingerprint": candidate.geometry_fingerprint,
                }
            )
        else:
            serialized.append(
                {
                    "key": candidate.key,
                    "site_id": str(candidate.site.id),
                    "source_relaxation_run_id": str(candidate.run.id),
                    "source_relaxation_job_id": str(candidate.job.id),
                    "relaxed_structure_id": str(candidate.structure.id),
                    "label": labels.get(candidate.key, "site"),
                    "charge_state": charge_state_for_job(candidate.job),
                }
            )
    return serialized


#: The key, in a Hyperfine Coupling or Quantum Corrections definition's
#: ``configuration``, of the source keys chosen for the page with ``Add sites…``.
SELECTED_SOURCES_KEY = "selected_sources"


def selected_source_keys(definition: CalculationDefinition | None) -> list[str]:
    """Return the source keys chosen for a relaxed-site page, in the order they were chosen.

    Read from ``definition``'s ``configuration["selected_sources"]``; a
    missing or malformed list reads as none, and a key repeated is given once.
    """

    config = definition.parameters.get("configuration") if definition is not None else None
    raw = config.get(SELECTED_SOURCES_KEY) if isinstance(config, Mapping) else None
    if not isinstance(raw, list):
        return []
    return list(dict.fromkeys(str(key).strip() for key in raw if str(key).strip()))


def remove_selected_sources(
    definition: CalculationDefinition, removed: Sequence[str], kept: Iterable[str]
) -> None:
    """Take the chosen sources ``removed`` names off a relaxed-site ``definition``.

    They leave ``selected_sources`` and the stored ``sources``, and their site
    and relaxed structure leave the definition's inputs unless a source that
    stays still uses them: the stored entries left, and ``kept`` (the keys of
    the page's other rows, those with a job included). A site is named by the
    first part of its source key. A structure is dropped only when every
    source that stays has a stored entry naming its structure, so none a
    remaining row needs is dropped.
    """

    gone = set(removed)
    config = definition.parameters.setdefault("configuration", {})
    if not isinstance(config, dict):
        return
    config[SELECTED_SOURCES_KEY] = [
        key for key in selected_source_keys(definition) if key not in gone
    ]
    stored = config.get("sources")
    entries = (
        [entry for entry in stored if isinstance(entry, dict)] if isinstance(stored, list) else []
    )
    removed_entries = [entry for entry in entries if str(entry.get("key")) in gone]
    remaining_entries = [entry for entry in entries if str(entry.get("key")) not in gone]
    if isinstance(stored, list):
        config["sources"] = [
            entry
            for entry in stored
            if not (isinstance(entry, dict) and str(entry.get("key")) in gone)
        ]
    remaining_keys = {
        *(str(key) for key in kept),
        *config[SELECTED_SOURCES_KEY],
        *(str(entry.get("key")) for entry in remaining_entries if entry.get("key")),
    } - gone

    kept_sites = {key.partition(":")[0] for key in remaining_keys} | {
        str(entry.get("site_id")) for entry in remaining_entries if entry.get("site_id")
    }
    dropped_sites = {key.partition(":")[0] for key in gone} - kept_sites
    definition.input_site_ids = [
        site_id for site_id in definition.input_site_ids if str(site_id) not in dropped_sites
    ]

    structures_by_key = {
        str(entry.get("key")): str(entry.get("relaxed_structure_id"))
        for entry in remaining_entries
        if entry.get("key") and entry.get("relaxed_structure_id")
    }
    if any(key not in structures_by_key for key in remaining_keys):
        return
    dropped_structures = {
        str(entry.get("relaxed_structure_id"))
        for entry in removed_entries
        if entry.get("relaxed_structure_id")
    } - set(structures_by_key.values())
    definition.input_structure_ids = [
        structure_id
        for structure_id in definition.input_structure_ids
        if str(structure_id) not in dropped_structures
    ]


def relaxed_site_row_keys(
    document: ProjectDocument | None, definition: CalculationDefinition | None
) -> list[str]:
    """Return the source keys of a relaxed-site page's rows.

    A Hyperfine Coupling or Quantum Corrections page lists the sites chosen
    for it (:func:`selected_source_keys`), then every other row ``definition``
    binds to a job the project still holds. Rows that were only listed or
    configured, never submitted, are not rows.
    """

    if document is None or definition is None:
        return []
    return list(
        dict.fromkeys(
            [*selected_source_keys(definition), *_relaxed_site_job_keys(document, definition)]
        )
    )


def relaxed_site_job_keys(
    document: ProjectDocument | None, definition: CalculationDefinition | None
) -> set[str]:
    """Return the row keys ``definition`` binds to a job the project still holds.

    A Quantum Corrections row's job is its phonon job, or the single point an
    older version ran for it.
    """

    return set(_relaxed_site_job_keys(document, definition))


def _relaxed_site_job_keys(
    document: ProjectDocument | None, definition: CalculationDefinition | None
) -> list[str]:
    if document is None or definition is None:
        return []
    return list(
        dict.fromkeys(
            key for key, job_id in _source_row_jobs(definition) if job_id in document.jobs
        )
    )


def _source_row_jobs(definition: CalculationDefinition) -> Iterable[tuple[str, UUID]]:
    """Yield row bindings, including legacy Quantum Corrections single points."""

    for mapping_name in (*ROW_JOB_MAPPING_KEYS, QUANTUM_SINGLEPOINT_JOB_MAPPING):
        mapping = definition.parameters.get(mapping_name)
        if isinstance(mapping, Mapping):
            for key, raw_id in mapping.items():
                if (job_id := uuid_or_none(str(raw_id))) is not None:
                    yield str(key), job_id


#: Prefix of a relaxed-site table key for a read-only historical or orphaned result row.
RESULT_ROW_PREFIX = "result:"
#: Prefix of a relaxed-site table key for a read-only orphaned job row (no completed result).
JOB_ROW_PREFIX = "job:"


def result_row_key(result_id: UUID | str) -> str:
    """Return the table key for a read-only historical or orphaned result row."""

    return f"{RESULT_ROW_PREFIX}{result_id}"


def job_row_key(job_id: UUID | str) -> str:
    """Return the table key for a read-only orphaned job row with no completed result."""

    return f"{JOB_ROW_PREFIX}{job_id}"


def run_for_result(
    document: ProjectDocument | None, result: Result | None
) -> CalculationRun | None:
    """Return the calculation run owning ``result`` via ``calculation_run_id`` or ``run.result_id``."""

    if document is None or result is None:
        return None
    if result.calculation_run_id is not None:
        run = document.runs.get(result.calculation_run_id)
        if run is not None:
            return run
    for run in document.runs.values():
        if run.result_id == result.id:
            return run
    return None


def newest_results_for_calc_type(
    document: ProjectDocument | None,
    calc_type: str,
    *,
    require_mapping_data: bool = False,
) -> tuple[dict[UUID, Result], list[Result]]:
    """Return ``(newest result per job_id, standalone results with no job)`` for ``calc_type``.

    Matches result ownership bidirectionally via both ``result.calculation_run_id``
    and ``run.result_id == result.id`` (matching :func:`job_runs_and_results`).
    """

    if document is None:
        return {}, []
    run_by_result_id = {
        run.result_id: run for run in document.runs.values() if run.result_id is not None
    }
    by_job: dict[UUID, Result] = {}
    standalone: list[Result] = []
    for result in document.results.values():
        if result.result_type != calc_type:
            continue
        if require_mapping_data and not isinstance(result.data, Mapping):
            continue
        run = (
            document.runs.get(result.calculation_run_id)
            if result.calculation_run_id is not None
            else None
        ) or run_by_result_id.get(result.id)
        job_id = run.job_id if run is not None else None
        if job_id is None:
            standalone.append(result)
            continue
        current = by_job.get(job_id)
        if current is None or as_aware_utc(result.created_at) >= as_aware_utc(current.created_at):
            by_job[job_id] = result
    return by_job, standalone


def _document_entity(entities: Mapping[UUID, object], raw_id: object) -> object | None:
    """Return the entity ``raw_id`` names in ``entities``, or ``None``."""

    if not raw_id:
        return None
    try:
        return entities.get(UUID(str(raw_id)))
    except ValueError:
        return None


def _stored_source_entry(
    definition: CalculationDefinition | None, bound_key: str | None
) -> Mapping[str, object] | None:
    """Return the stored ``configuration['sources']`` entry matching ``bound_key``, if any."""

    return _stored_sources_by_key(definition).get(bound_key) if definition and bound_key else None


def _stored_sources_by_key(
    definition: CalculationDefinition,
) -> dict[str, Mapping[str, object]]:
    config = definition.parameters.get("configuration")
    sources = config.get("sources") if isinstance(config, Mapping) else None
    entries: dict[str, Mapping[str, object]] = {}
    if isinstance(sources, list):
        for entry in sources:
            if isinstance(entry, Mapping):
                key = str(entry.get("key") or entry.get("site_id") or "").strip()
                if key:
                    entries.setdefault(key, entry)
    return entries


def _site_label_for_provenance(
    document: ProjectDocument,
    site: MuonSite,
    source_job: Job | None,
    names: Mapping[str, str],
    records: Mapping[str, StoppingSite],
) -> str:
    source_key = quantum_source_key(document, site, source_job)
    record = records.get(source_key)
    return (
        names.get(source_key)
        or (record.name.strip() if record is not None and record.name.strip() else "")
        or site.label
    )


def orphan_result_site_label(
    document: ProjectDocument,
    result: Result | None,
    job: Job | None,
    names: Mapping[str, str],
    *,
    records: Mapping[str, StoppingSite] | None = None,
    bound_def: CalculationDefinition | None = None,
    bound_key: str | None = None,
    fallback: str = "Site",
) -> str:
    """Return a display site label for an orphaned or historical completed result or job.

    Resolves provenance in order: stopping-site record or live name for
    ``bound_key``, ``result.data`` source fields (``source_site_id`` /
    ``source_relaxation_job_id``), when ``bound_def`` is supplied the owning
    definition's stored ``configuration['sources']`` entry for ``bound_key``
    (and its ``site_id`` / ``label``) or the site referenced by ``bound_key``,
    the bound job's label, and finally ``fallback``.
    """

    by_key = records or {}
    if bound_key:
        record = by_key.get(bound_key)
        if record is not None and record.name.strip():
            return record.name.strip()
        if names.get(bound_key):
            return names[bound_key]
    data = result.data if result is not None and isinstance(result.data, Mapping) else {}
    site = _document_entity(document.sites, data.get("source_site_id"))
    if isinstance(site, MuonSite):
        source_job = _document_entity(document.jobs, data.get("source_relaxation_job_id"))
        site_label = _site_label_for_provenance(
            document,
            site,
            source_job if isinstance(source_job, Job) else None,
            names,
            by_key,
        )
        if site_label:
            return site_label
    if bound_def is not None:
        entry = _stored_source_entry(bound_def, bound_key)
        if entry is not None:
            entry_site = _document_entity(document.sites, entry.get("site_id"))
            if isinstance(entry_site, MuonSite):
                entry_job = _document_entity(document.jobs, entry.get("source_relaxation_job_id"))
                site_label = _site_label_for_provenance(
                    document,
                    entry_site,
                    entry_job if isinstance(entry_job, Job) else None,
                    names,
                    by_key,
                )
                if site_label:
                    return site_label
            entry_label = str(entry.get("label") or "").strip()
            if entry_label:
                return entry_label
        if bound_key:
            key_site = _document_entity(document.sites, bound_key.partition(":")[0])
            if isinstance(key_site, MuonSite) and key_site.label.strip():
                return key_site.label.strip()
    if job is not None and job.label.strip():
        return job.label.strip()
    return fallback


def orphan_result_charge_label(
    document: ProjectDocument,
    result: Result | None,
    *,
    records: Mapping[str, StoppingSite] | None = None,
    bound_def: CalculationDefinition | None = None,
    bound_key: str | None = None,
    fallback: str = "",
) -> str:
    """Return a display charge-state label for an orphaned or historical completed result or job.

    Resolves ``result.data['charge_state']`` first. When ``bound_def``,
    ``records`` or ``bound_key`` is supplied, falls back through the owning
    definition's stored ``configuration['sources']`` entry (its
    ``charge_state`` or ``source_relaxation_job_id``), the stopping-site
    record for ``bound_key``, ``result.data['source_relaxation_job_id']``, and
    ``bound_key``'s charge suffix or site link, before ``fallback``.
    """

    data = result.data if result is not None and isinstance(result.data, Mapping) else {}
    charge_state = data.get("charge_state")
    if isinstance(charge_state, str) and charge_state.strip():
        return muon_charge_state_label(charge_state)
    if bound_def is None and records is None and not bound_key:
        return fallback
    entry = _stored_source_entry(bound_def, bound_key)
    if entry is not None and (charge := _stored_site_charge(document, entry)):
        return muon_charge_state_label(charge)
    if bound_key and records:
        record = records.get(bound_key)
        if record is not None and record.charge_state.strip():
            return muon_charge_state_label(record.charge_state)
    source_job = _document_entity(document.jobs, data.get("source_relaxation_job_id"))
    if isinstance(source_job, Job):
        label = charge_state_label_for_job(source_job)
        if label:
            return label
    if bound_key and (charge := _site_key_charge(document, bound_key)):
        return muon_charge_state_label(charge)
    return fallback


def source_relaxation_parameter_values(
    job: Job,
    output_directory: Callable[[Job], Path | None],
    *,
    observed_only: bool = False,
) -> dict[str, object]:
    """Return the settings a follow-on row inherits from its source relaxation.

    Read from the relaxation's own ``.cell`` and ``.param``: the k-point grid,
    the cut-off energy, the exchange-correlation functional and the spin
    treatment, so the follow-on calculation stays comparable with the
    relaxation. A file that is missing or does not parse contributes nothing,
    except that a muonium source without a readable ``.param`` is taken to be
    spin-polarised, the default its relaxation is written with, unless
    ``observed_only`` asks for what the files show alone.
    """

    values: dict[str, object] = {}
    output_dir = output_directory(job)
    if output_dir is None:
        return values

    seed_name = job_seed_name(job, output_directory)
    cell_path = output_dir / f"{seed_name}.cell"
    parsed_cell: ParsedCell | None = None
    if cell_path.is_file():
        try:
            parsed_cell = parse_cell_file(cell_path)
        except (CellParseError, OSError, ValueError):
            parsed_cell = None
        if parsed_cell is not None and parsed_cell.cell_file.kpoint_mp_grid is not None:
            values["kpoint_mp_grid"] = tuple(
                int(component) for component in parsed_cell.cell_file.kpoint_mp_grid
            )

    param_path = output_dir / f"{seed_name}.param"
    assignments: dict[str, object] | None = None
    if param_path.is_file():
        try:
            assignments = parse_param_assignments(param_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            assignments = None
    if assignments is not None:
        cutoff = assignments.get("cut_off_energy")
        if cutoff is not None:
            values["cut_off_energy"] = cutoff
        xc_functional = assignments.get("xc_functional")
        if xc_functional is not None:
            values["xc_functional"] = xc_functional
        values["spin_polarized"] = run_is_spin_polarized(
            assignments,
            parsed_cell.atomic_spins if parsed_cell is not None else None,
        )
    elif not observed_only and charge_state_for_job(job) == MUONIUM_CHARGE_STATE:
        # Seed Spin polarized to True so the dialog reflects the workflow's
        # open-shell default when the source .param is unavailable.
        values["spin_polarized"] = True
    return values


# --- energy-barrier sources ---------------------------------------------------


def energy_barrier_generated_sources(document: ProjectDocument | None) -> list[dict[str, object]]:
    """Return every generated diffusion-path source, serialized.

    The union, merged by ``key``, of the paths held in the Energy Barriers form
    state and the ``sources`` stored in each energy-barriers definition's
    configuration, in document order.
    """

    if document is None:
        return []
    state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY, {})
    raw_sources = state.get("generated_sources", []) if isinstance(state, dict) else []
    sources = (
        [dict(source) for source in raw_sources if isinstance(source, dict)]
        if isinstance(raw_sources, list)
        else []
    )
    for definition in document.calculations.values():
        if (
            definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS
            or definition.calc_type != TRANSITION_STATE_SEARCH_SET_CALC_TYPE
        ):
            continue
        config = definition.parameters.get("configuration", {})
        if not isinstance(config, dict):
            continue
        raw_sources = config.get("sources", [])
        if not isinstance(raw_sources, list):
            continue
        sources = merge_serialized_sources(
            sources,
            [dict(source) for source in raw_sources if isinstance(source, dict)],
            key_field="key",
        )
    return sources


def energy_barrier_mutable_source_lists(document: ProjectDocument) -> list[list[dict]]:
    """Return every stored list of hop sources, in place, for a change to reach each copy.

    The form state's ``generated_sources`` and the ``sources`` of each Energy Barriers
    set definition's configuration.
    """

    lists: list[list[dict]] = []
    form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
    if isinstance(form_state, dict):
        raw = form_state.get("generated_sources")
        if isinstance(raw, list):
            lists.append(raw)
    for definition in document.calculations.values():
        if (
            definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS
            or definition.calc_type
            not in (
                NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
                TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            )
        ):
            continue
        config = definition.parameters.get("configuration")
        if isinstance(config, dict):
            raw = config.get("sources")
            if isinstance(raw, list):
                lists.append(raw)
    return lists


def energy_barrier_stored_hops(document: ProjectDocument | None) -> list[dict[str, object]]:
    """Return every stored hop once, from every list that holds hops.

    The lists of :func:`energy_barrier_mutable_source_lists` (the form, and NEB and
    transition-state-search set definitions), merged by ``key``: the first copy
    seen is the hop. A hop held only in a definition is included, so Add hops can
    judge it and never gives its key to another hop.
    """

    if document is None:
        return []
    merged: dict[str, dict[str, object]] = {}
    for sources in energy_barrier_mutable_source_lists(document):
        for source in sources:
            if not isinstance(source, dict):
                continue
            key = str(source.get("key", "")).strip()
            if key and key not in merged:
                merged[key] = dict(source)
    return list(merged.values())


def remove_stored_hops(document: ProjectDocument, keys: Collection[str]) -> bool:
    """Remove the stored hops with ``keys`` from every list that holds hops.

    Returns whether any copy was removed.
    """

    wanted = {str(key) for key in keys if str(key)}
    if not wanted:
        return False
    removed = False
    for sources in energy_barrier_mutable_source_lists(document):
        kept = [
            source
            for source in sources
            if not (isinstance(source, dict) and str(source.get("key", "")).strip() in wanted)
        ]
        if len(kept) != len(sources):
            sources[:] = kept
            removed = True
    return removed


def energy_barrier_form_state(document: ProjectDocument | None) -> dict[str, object]:
    """Return a copy of the Energy Barriers form state, or ``{}``."""

    if document is None:
        return {}
    raw = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY, {})
    return dict(raw) if isinstance(raw, dict) else {}


def energy_barrier_max_path_length_text(document: ProjectDocument | None) -> str:
    """Return the stored maximum path length as the form shows it, or ``""``."""

    raw = energy_barrier_form_state(document).get("max_path_length_ang")
    if raw in (None, ""):
        return ""
    try:
        return f"{float(raw):.6g}"
    except (TypeError, ValueError):
        return ""


def eligible_energy_barrier_endpoint_candidates(
    document: ProjectDocument | None,
) -> list[QuantumSourceCandidate]:
    """Return relaxed equilibrium sites eligible as Energy Barriers path endpoints.

    Excludes transition-state sites in their charge state so only equilibrium
    stopping sites can be picked as initial or final hop endpoints.
    """

    return [
        candidate
        for candidate in eligible_quantum_source_candidates(document)
        if not phonon_source_is_transition_state(candidate)
    ]


def _transition_state_source_keys(document: ProjectDocument | None) -> set[str]:
    if document is None:
        return set()
    keys: set[str] = {
        candidate.key
        for candidate in eligible_quantum_source_candidates(document)
        if phonon_source_is_transition_state(candidate)
    }
    for site in document.sites.values():
        for charge_state in site_transition_state_charges(site):
            keys.add(site_source_key_for_charge(document, site, charge_state))
    return keys


def selected_energy_barrier_endpoint_keys(
    document: ProjectDocument | None,
    available_keys: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Return the ``(initial, final)`` endpoint keys the form selects.

    ``available_keys`` are the endpoints the pickers offer, in order (default:
    every eligible equilibrium source). Transition-state keys are always
    excluded even when ``available_keys`` is passed explicitly. A missing
    selection, or one not among the remaining keys, falls back to the first
    available key for the initial endpoint and the first other available key
    for the final one.
    """

    if available_keys is None:
        available = [
            candidate.key for candidate in eligible_energy_barrier_endpoint_candidates(document)
        ]
    else:
        ts_keys = _transition_state_source_keys(document)
        available = [key for key in available_keys if key not in ts_keys]
    state = energy_barrier_form_state(document)
    reactant_key = str(state.get("selected_reactant_key", "")).strip()
    product_key = str(state.get("selected_product_key", "")).strip()
    if reactant_key not in available:
        reactant_key = available[0] if available else ""
    if product_key not in available:
        product_key = next((key for key in available if key != reactant_key), "")
    return reactant_key, product_key


def energy_barrier_source_label(candidate: EnergyBarrierSourceCandidate) -> str:
    """Return a generated path's label, ``"{initial}_to_{final}_path{n}"``."""

    reactant = quantum_source_base_label(candidate.reactant, "reactant")
    product = quantum_source_base_label(candidate.product, "product")
    return f"{reactant}_to_{product}_path{candidate.path_index}"


def serialize_energy_barrier_source_candidates(
    candidates: Iterable[EnergyBarrierSourceCandidate],
) -> list[dict[str, object]]:
    """Return the stored form of generated paths, as the form state holds them."""

    return [
        {
            "key": candidate.key,
            "label": energy_barrier_source_label(candidate),
            "path_index": candidate.path_index,
            "reactant_site_id": str(candidate.reactant.site.id),
            "product_site_id": str(candidate.product.site.id),
            "reactant_run_id": str(candidate.reactant.run.id),
            "product_run_id": str(candidate.product.run.id),
            "reactant_job_id": str(candidate.reactant.job.id),
            "product_job_id": str(candidate.product.job.id),
            "reactant_structure_id": str(candidate.reactant.structure.id),
            "product_structure_id": str(candidate.product.structure.id),
            "path_start_fractional": list(candidate.path.start_fractional),
            "path_end_fractional": list(candidate.path.end_fractional),
            "path_length_ang": candidate.path.length_ang,
            "charge_state": charge_state_for_job(candidate.reactant.job),
        }
        for candidate in candidates
    ]


def energy_barrier_path_preview_structure(
    document: ProjectDocument | None,
    candidate: EnergyBarrierSourceCandidate,
) -> Structure:
    """Return the pristine supercell a generated path is drawn in.

    The host is expanded to the initial endpoint's relaxed cell and moved by that
    cell's rigid host drift
    (:func:`~mufinder.science.energy_barriers.cell_host_drift`), the frame the hop's
    positions and its transition-state candidates are in. Raises
    ``ValueError`` with a user-facing reason when there is no document or host,
    a lattice is malformed, or the endpoint cell is not an integer supercell of
    the host.
    """

    if document is None:
        raise ValueError("No project document is loaded.")
    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    if host is None:
        raise ValueError("A pristine host structure is required for the path preview.")

    pristine_lattice = np.asarray(host.lattice_vectors, dtype=float)
    target_lattice = np.asarray(candidate.reactant.structure.lattice_vectors, dtype=float)
    if pristine_lattice.shape != (3, 3) or target_lattice.shape != (3, 3):
        raise ValueError("Energy barrier path preview requires 3x3 lattice vectors.")

    matrix = np.rint(target_lattice @ np.linalg.inv(pristine_lattice)).astype(int)
    if not np.allclose(matrix @ pristine_lattice, target_lattice, atol=1e-6):
        raise ValueError(
            "Could not construct a pristine supercell matching the relaxed endpoint cell."
        )

    expanded_structure, _spins = build_supercell_structure(host, matrix.tolist())
    drift = cell_host_drift(host, candidate.reactant.structure)
    return replace(
        expanded_structure,
        fractional_positions=[
            [float(value) for value in np.asarray(position, dtype=float) + drift]
            for position in expanded_structure.fractional_positions
        ],
        label=f"{energy_barrier_source_label(candidate)} preview",
        origin="energy_barriers_path_preview",
        parent_structure_id=host.id,
    )


def enumerate_energy_barrier_source_candidates(
    document: ProjectDocument | None,
    reactant_key: str,
    product_key: str,
    *,
    max_distance_ang: float | None = None,
) -> list[EnergyBarrierSourceCandidate]:
    """Enumerate the distinct muon paths between two eligible quantum sources.

    Returns nothing when either endpoint is not eligible, the endpoints differ in
    charge state, either relaxed structure does not descend from the project
    host, or the path enumeration fails. Paths are numbered from 1.
    """

    if document is None:
        return []
    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    candidates = eligible_quantum_source_candidates(document)
    by_key = {candidate.key: candidate for candidate in candidates}
    reactant = by_key.get(reactant_key)
    product = by_key.get(product_key)
    if host is None or reactant is None or product is None:
        return []
    if phonon_source_is_transition_state(reactant) or phonon_source_is_transition_state(product):
        return []
    if charge_state_for_job(reactant.job) != charge_state_for_job(product.job):
        return []
    if (
        reactant.structure.parent_structure_id != host.id
        or product.structure.parent_structure_id != host.id
    ):
        return []
    try:
        paths = enumerate_distinct_muon_paths(
            pristine_structure=host,
            reactant_structure=reactant.structure,
            product_structure=product.structure,
            max_distance_ang=max_distance_ang,
            charge_state=charge_state_for_job(reactant.job),
        )
    except EnergyBarrierError:
        return []
    return [
        EnergyBarrierSourceCandidate(
            key=_path_key(reactant.key, product.key, path_index),
            reactant=reactant,
            product=product,
            path=path,
            path_index=path_index,
        )
        for path_index, path in enumerate(paths, start=1)
    ]


def stored_hop_charge_state(
    document: ProjectDocument | None, source: Mapping[str, object]
) -> str | None:
    """Return a stored hop's canonical charge state, deriving a legacy row's from its endpoint job.

    A row saved without ``charge_state`` takes the charge state of its initial, then
    its final, endpoint's job (found directly or through its run); ``None`` when
    neither says.
    """

    raw = canonical_charge_state(str(source.get("charge_state") or ""))
    if raw:
        return raw
    if document is None:
        return None
    return _hop_endpoint_charge_state(document, source, "reactant") or _hop_endpoint_charge_state(
        document, source, "product"
    )


def _hop_endpoint_charge_state(
    document: ProjectDocument, source: Mapping[str, object], side: str
) -> str | None:
    """Return the charge state the ``side`` endpoint's job (direct or through its run) ran in."""

    job_id = uuid_from_source(source, f"{side}_job_id")
    job = document.jobs.get(job_id) if job_id is not None else None
    if job is None:
        run_id = uuid_from_source(source, f"{side}_run_id")
        run = document.runs.get(run_id) if run_id is not None else None
        if run is not None and run.job_id is not None:
            job = document.jobs.get(run.job_id)
    return charge_state_for_job(job)


def hop_charge_state_problem(document: ProjectDocument, source: Mapping[str, object]) -> str:
    """Return why a stored hop's muon charge state cannot set an NEB job's charge, else ``""``.

    The charge state stored with the hop and those of its endpoint relaxations
    must agree. A hop saved without one needs both endpoints'.
    """

    stored = canonical_charge_state(str(source.get("charge_state") or "")) or None
    endpoints = [
        _hop_endpoint_charge_state(document, source, side) for side in ("reactant", "product")
    ]
    known = {state for state in (stored, *endpoints) if state is not None}
    if not known <= MUON_RELAXATION_CHARGES.keys() or (stored is None and None in endpoints):
        return (
            "The muon charge state of this hop is not known, so the total charge of its NEB job "
            "cannot be set. Remove the hop, then add it again from two relaxed sites."
        )
    if len(known) > 1:
        return (
            "The muon charge state of this hop and its endpoint relaxations do not match, so the "
            "total charge of its NEB job cannot be set. Remove the hop, then add it again from two "
            "sites relaxed in the same charge state."
        )
    return ""


def _path_key(reactant_key: str, product_key: str, path_index: int) -> str:
    return f"{reactant_key}:{product_key}:{path_index}"


@dataclass(frozen=True, slots=True)
class RegeneratedHops:
    """Regenerated hops with the keys of the stored hops they repeat, from :func:`keep_stored_path_keys`."""

    candidates: list[EnergyBarrierSourceCandidate]
    #: Why each stored hop of the pair that keeps its row (a key in ``durable_keys``)
    #: is not a hop under the operations used, by key. These rows stay for
    #: inspection and cannot be submitted.
    invalid_reasons: dict[str, str] = dataclass_field(default_factory=dict)
    #: The keys of the stored hops of the pair that are hops under the operations
    #: used, listed or not (a hop longer than the maximum length is still one).
    valid_keys: frozenset[str] = frozenset()
    #: The keys of the stored hops that are not hops and keep nothing; see
    #: :attr:`StoredHopJudgement.removable_keys`.
    removable_keys: frozenset[str] = frozenset()


def keep_stored_path_keys(
    document: ProjectDocument | None,
    candidates: Sequence[EnergyBarrierSourceCandidate],
    stored_sources: object,
    *,
    durable_keys: Collection[str] = (),
    judgement: StoredHopJudgement | None = None,
) -> RegeneratedHops:
    """Give regenerated hops the keys of the stored hops they repeat.

    A key binds a hop to its NEB job, band and settings, so a hop generated again
    keeps its key, and a new hop does not take the key of a stored hop that keeps
    its row. A stored hop of the same pair, charge state and endpoint structures is
    matched by its ordered endpoint images: it repeats the candidate whose start and
    end an operation of the hop symmetry for that charge state
    (:func:`~mufinder.science.energy_barriers.hop_symmetry_operations`) maps its
    start and end onto (or end and start, for a hop between images of one site),
    by :func:`~mufinder.science.energy_barriers.equivalent_path_indexes`. Each
    candidate takes the key of at most one stored hop, preferring one whose key is
    in ``durable_keys`` (one with a job, result or saved settings); a stored hop
    never gives its key to two candidates. Every other candidate takes the next
    index above the matched and durable hops whose key no kept hop holds.

    Whether a stored hop is still a hop is decided from the hop itself, not from
    the listed candidates, by :func:`judge_stored_hops`. A hop that is one but was
    not listed this time (longer than the maximum length, or equivalent to another
    row's hop) is left as it is, in :attr:`RegeneratedHops.valid_keys`. A durable
    stored hop that is not one gets a reason in
    :attr:`RegeneratedHops.invalid_reasons`, and it is not matched, so it keeps its
    own key and a listed hop takes another. With nothing stored the candidates are
    returned unchanged. ``judgement`` is the caller's :func:`judge_stored_hops` of
    every stored copy, when it judged more hops than ``stored_sources`` holds.
    """

    if not candidates:
        return RegeneratedHops([])
    first = candidates[0]
    charge_state = charge_state_for_job(first.reactant.job)
    pair = _pair_stored_hops(
        document,
        stored_sources,
        reactant_site_id=str(first.reactant.site.id),
        product_site_id=str(first.product.site.id),
        charge_state=charge_state,
    )
    if not pair:
        if judgement is None:
            return RegeneratedHops(list(candidates))
        return RegeneratedHops(
            list(candidates),
            judgement.invalid_reasons,
            judgement.valid_keys,
            judgement.removable_keys,
        )
    judged = judgement or judge_stored_hops(
        document,
        stored_sources,
        reactant_site_id=str(first.reactant.site.id),
        product_site_id=str(first.product.site.id),
        charge_state=charge_state,
        durable_keys=durable_keys,
    )
    unreachable_keys = set(judged.invalid_reasons) | judged.removable_keys

    def stored_key(source: Mapping[str, object]) -> str:
        return str(source.get("key", "")).strip()

    # Only hops stored for these endpoint structures share their cell, so only
    # their positions can be compared with the candidates'. A hop that is not a hop
    # under the operations is not compared: it cannot stand for a listed one.
    hops: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    readable: list[Mapping[str, object]] = []
    for source in pair:
        key = stored_key(source)
        if (
            not _stored_path_index(source)
            or not key
            or key in judged.invalid_reasons
            or str(source.get("reactant_structure_id", "")) != str(first.reactant.structure.id)
            or str(source.get("product_structure_id", "")) != str(first.product.structure.id)
        ):
            continue
        ends = _stored_hop_ends(source)
        if ends is None or id(source) in judged.unreachable_ids or key in unreachable_keys:
            continue
        hops.append(ends)
        readable.append(source)
    host_id = document.project.host_structure_id if document is not None else None
    host = document.structures.get(host_id) if document is not None and host_id else None
    indexes: list[int | None] = [None] * len(hops)
    if host is not None and hops:
        try:
            indexes = equivalent_path_indexes(
                pristine_structure=host,
                reactant_structure=first.reactant.structure,
                product_structure=first.product.structure,
                hops=hops,
                paths=[candidate.path for candidate in candidates],
                charge_state=charge_state,
            )
        except ValueError:
            pass
    matched: dict[int, Mapping[str, object]] = {}
    for source, index in zip(readable, indexes, strict=True):
        if index is None:
            continue
        current = matched.get(index)
        if current is None or (
            stored_key(source) in durable_keys and stored_key(current) not in durable_keys
        ):
            matched[index] = source

    kept_sources = [
        source
        for source in pair
        if any(source is match for match in matched.values()) or stored_key(source) in durable_keys
    ]
    # A hop that is not a hop is removed, and its key is not given to a listed hop,
    # so no copy left elsewhere can stand in for that hop.
    taken_keys = {stored_key(source) for source in kept_sources} | judged.removable_keys
    next_index = max((_stored_path_index(source) for source in kept_sources), default=0) + 1
    kept: list[EnergyBarrierSourceCandidate] = []
    for position, candidate in enumerate(candidates):
        match = matched.get(position)
        if match is not None:
            path = candidate.path
            if stored_key(match) in durable_keys:
                # A job, result or saved settings were made for the stored hop's own
                # positions, so they stay; only a hop without them takes the new ones.
                start, end = hops[next(i for i, item in enumerate(readable) if item is match)]
                length = float_from_source(match, "path_length_ang")
                path = MuonPath(
                    start_fractional=start,
                    end_fractional=end,
                    length_ang=length if length is not None else path.length_ang,
                )
            kept.append(
                replace(
                    candidate,
                    key=stored_key(match),
                    path_index=_stored_path_index(match),
                    path=path,
                )
            )
            continue
        key = _path_key(candidate.reactant.key, candidate.product.key, next_index)
        while key in taken_keys:
            next_index += 1
            key = _path_key(candidate.reactant.key, candidate.product.key, next_index)
        kept.append(replace(candidate, key=key, path_index=next_index))
        taken_keys.add(key)
        next_index += 1
    return RegeneratedHops(kept, judged.invalid_reasons, judged.valid_keys, judged.removable_keys)


@dataclass(frozen=True, slots=True)
class StoredHopJudgement:
    """Which stored hops of a pair are hops under the operations, from :func:`judge_stored_hops`."""

    #: Why each durable stored hop that is not a hop is not one, by key.
    invalid_reasons: dict[str, str] = dataclass_field(default_factory=dict)
    #: The keys of the stored hops that are hops.
    valid_keys: frozenset[str] = frozenset()
    #: ``id()`` of each stored hop that is not a hop, durable or not.
    unreachable_ids: frozenset[int] = frozenset()
    #: The keys of the stored hops that are not hops and keep nothing (no job,
    #: settings or saddle): Add hops removes them from every store.
    removable_keys: frozenset[str] = frozenset()


def judge_stored_hops(
    document: ProjectDocument | None,
    stored_sources: object,
    *,
    reactant_site_id: str,
    product_site_id: str,
    charge_state: str | None,
    durable_keys: Collection[str] = (),
) -> StoredHopJudgement:
    """Decide which stored hops of a pair are still hops under the operations.

    A stored hop of the pair and charge state is a hop when both its ordered
    endpoints are images of its own relaxed endpoint structures' muons under
    :func:`~mufinder.science.energy_barriers.hop_symmetry_operations`
    (:func:`~mufinder.science.energy_barriers.hop_endpoints_reachable`), whatever
    was listed this time. Each hop is judged against the structures it was stored
    with, so a hop from an earlier relaxation of the sites is judged too. A hop
    whose structures, host or positions cannot be read, or whose symmetry cannot be
    found, is not judged. ``stored_sources`` is every stored copy, such as
    :func:`energy_barrier_stored_hops` gives.
    """

    pair = _pair_stored_hops(
        document,
        stored_sources,
        reactant_site_id=reactant_site_id,
        product_site_id=product_site_id,
        charge_state=charge_state,
    )
    host_id = document.project.host_structure_id if document is not None else None
    host = document.structures.get(host_id) if document is not None and host_id else None
    if document is None or host is None or not pair:
        return StoredHopJudgement()
    groups: dict[tuple[str, str], list[tuple[Mapping[str, object], tuple]]] = {}
    for source in pair:
        ends = _stored_hop_ends(source)
        if ends is None:
            continue
        structures = (
            str(source.get("reactant_structure_id", "")),
            str(source.get("product_structure_id", "")),
        )
        groups.setdefault(structures, []).append((source, ends))
    reasons: dict[str, str] = {}
    valid: set[str] = set()
    unreachable: set[int] = set()
    removable: set[str] = set()
    for (reactant_id, product_id), members in groups.items():
        reactant = document.structures.get(uuid_or_none(reactant_id))
        product = document.structures.get(uuid_or_none(product_id))
        if reactant is None or product is None:
            continue
        try:
            symmetry = hop_symmetry_operations(
                host, reactant, charge_state=charge_state, tolerate_strain=False
            )
            reachable = hop_endpoints_reachable(
                pristine_structure=host,
                reactant_structure=reactant,
                product_structure=product,
                hops=[ends for _source, ends in members],
                charge_state=charge_state,
            )
        except ValueError:
            continue
        if symmetry is None:
            # No operations were found, which says nothing either way.
            continue
        for (source, _ends), ends_reached in zip(members, reachable, strict=True):
            key = str(source.get("key", "")).strip()
            if all(ends_reached):
                if key:
                    valid.add(key)
                continue
            unreachable.add(id(source))
            if key and key in durable_keys:
                reasons[key] = invalid_hop_reason(ends_reached, symmetry.label)
            elif key:
                removable.add(key)
    return StoredHopJudgement(
        reasons, frozenset(valid), frozenset(unreachable), frozenset(removable - set(reasons))
    )


def _pair_stored_hops(
    document: ProjectDocument | None,
    stored_sources: object,
    *,
    reactant_site_id: str,
    product_site_id: str,
    charge_state: str | None,
) -> list[Mapping[str, object]]:
    """The stored hops of a site pair in ``charge_state`` (a legacy row by its endpoint job)."""

    return [
        source
        for source in (stored_sources if isinstance(stored_sources, list) else ())
        if isinstance(source, dict)
        and is_pair_source(
            source,
            reactant_site_id=reactant_site_id,
            product_site_id=product_site_id,
            charge_state=charge_state,
        )
        and stored_hop_charge_state(document, source) in (None, charge_state)
    ]


def _stored_hop_ends(
    source: Mapping[str, object],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """A stored hop's start and end, or ``None`` when either is missing or not finite."""

    try:
        start = fractional_triplet_from_source(source, "path_start_fractional")
        end = fractional_triplet_from_source(source, "path_end_fractional")
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (*start, *end)):
        return None
    return start, end


#: How the reason :func:`invalid_hop_reason` gives starts, so a later Add hops can
#: replace or clear its own reason but never one a reclassification set.
INVALID_HOP_REASON_PREFIX = "Not listed by Add hops:"
#: How the reasons Add hops set before :data:`INVALID_HOP_REASON_PREFIX` start; a
#: saved project can hold them, and Add hops replaces or clears them like its own.
LEGACY_ADD_HOPS_REASON_PREFIXES = ("Not regenerated:",)


def is_add_hops_reason(reason: str) -> bool:
    """Whether ``reason`` is one Add hops set on a stored hop (now or before)."""

    return reason.startswith((INVALID_HOP_REASON_PREFIX, *LEGACY_ADD_HOPS_REASON_PREFIXES))


#: Why a stored hop that keeps its row for its job, result or settings is not a hop
#: under the operations ``{symmetry}`` names.
INVALID_HOP_REASON = INVALID_HOP_REASON_PREFIX + " this hop is not valid under {symmetry}. {detail}"


def mark_invalid_hops(
    document: ProjectDocument,
    reasons: Mapping[str, str],
    valid_keys: Collection[str] = (),
) -> bool:
    """Record on each stored hop in ``reasons`` why it is not a hop after Add hops.

    Returns whether any stored copy changed.

    The reason is the hop's ``stale_reason`` in every stored copy of the hop
    (:func:`energy_barrier_mutable_source_lists`), so the row stays for inspection
    and cannot be submitted (:func:`energy_barrier_source_stale_reason`). A hop in
    ``valid_keys`` is a hop, so a reason an earlier Add hops left on any copy of it
    is cleared. A reason an endpoint's reclassification set stays: it says what to
    resolve first.
    """

    valid = set(valid_keys)
    changed = False
    for sources in energy_barrier_mutable_source_lists(document):
        for source in sources:
            if not isinstance(source, dict):
                continue
            key = str(source.get("key", "")).strip()
            existing = str(source.get("stale_reason") or "")
            ours = not existing or is_add_hops_reason(existing)
            reason = reasons.get(key)
            if reason and ours:
                changed = changed or existing != reason
                source["stale_reason"] = reason
            elif key in valid and existing and ours:
                source.pop("stale_reason", None)
                changed = True
    return changed


def invalid_hop_reason(reachable: tuple[bool, bool], symmetry_label: str) -> str:
    """Say why a stored hop whose ends ``reachable`` flags is not a hop under ``symmetry_label``."""

    symmetry = symmetry_label or "the host's symmetry"
    start_reachable, end_reachable = reachable
    if not (start_reachable or end_reachable):
        detail = (
            "Its initial and final positions are not symmetry images of the relaxed sites. "
            "Relax a muon at each of those positions separately and add the hop between them."
        )
    elif not start_reachable:
        detail = (
            "Its initial position is not a symmetry image of the relaxed initial site. "
            "Relax a muon at that position separately and add the hop from it."
        )
    else:
        detail = (
            "Its final position is not a symmetry image of the relaxed final site. "
            "Relax a muon at that position separately and add the hop to it."
        )
    return INVALID_HOP_REASON.format(symmetry=symmetry, detail=detail)


def invalid_hop_explanation(stale_reason: str) -> str:
    """Return an Add hops reason as a sentence on the hop alone, or ``""`` for another reason.

    ``"Not listed by Add hops: this hop is not valid under …"`` becomes
    ``"This hop is not valid under …"``, for a place that is not about Add hops.
    """

    if not stale_reason.startswith(INVALID_HOP_REASON_PREFIX):
        return ""
    rest = stale_reason[len(INVALID_HOP_REASON_PREFIX) :].strip()
    return rest[:1].upper() + rest[1:]


def _stored_path_index(source: Mapping[str, object]) -> int:
    value = source.get("path_index")
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def energy_barrier_hop_symmetry(
    document: ProjectDocument | None, reactant_key: str
) -> SpinSymmetry | None:
    """Return the operations hops from ``reactant_key`` use, and which policy chose them.

    The set is :func:`~mufinder.science.energy_barriers.hop_symmetry_operations` for
    the reactant's relaxed cell and charge state. ``None`` when there is no host or
    no eligible reactant, the reactant does not descend from the host, or the
    symmetry cannot be determined.
    """

    if document is None:
        return None
    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    reactant = quantum_source_candidate_by_key(document, reactant_key) if reactant_key else None
    if host is None or reactant is None or reactant.structure.parent_structure_id != host.id:
        return None
    try:
        # The cell rule hop enumeration applies, so the note never describes hops
        # that cannot be listed.
        return hop_symmetry_operations(
            host,
            reactant.structure,
            charge_state=charge_state_for_job(reactant.job),
            tolerate_strain=False,
        )
    except ValueError:  # EnergyBarrierError, or a malformed host or endpoint cell
        return None


def energy_barrier_hop_copies(
    document: ProjectDocument | None,
    frame_structure: Structure,
    start_cartesian: Sequence[float],
    end_cartesian: Sequence[float],
    *,
    charge_state: str | None,
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """Return the symmetry copies of the hop ``start → end`` in ``frame_structure``'s cell.

    The hop is drawn in ``frame_structure``'s frame (Å, the end unwrapped from the
    start); the copies are
    :func:`~mufinder.science.energy_barriers.hop_symmetry_copies` for the
    project host and ``charge_state``, as (start, end) pairs in Å. Empty when there
    is no host, the cell is not a supercell of it, or the symmetry cannot be found.
    """

    if document is None:
        return ()
    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    if host is None:
        return ()
    lattice = np.asarray(frame_structure.lattice_vectors, dtype=float)
    try:
        inverse = np.linalg.inv(lattice)
        copies = hop_symmetry_copies(
            pristine_structure=host,
            frame_structure=frame_structure,
            start_fractional=np.asarray(start_cartesian, dtype=float) @ inverse,
            end_fractional=np.asarray(end_cartesian, dtype=float) @ inverse,
            charge_state=charge_state,
        )
    except (ValueError, np.linalg.LinAlgError):  # EnergyBarrierError, or a malformed cell
        return ()

    def cartesian(fractional: Sequence[float]) -> tuple[float, float, float]:
        point = np.asarray(fractional, dtype=float) @ lattice
        return (float(point[0]), float(point[1]), float(point[2]))

    return tuple((cartesian(start), cartesian(end)) for start, end in copies)


def energy_barrier_magnetic_counterparts(
    document: ProjectDocument | None,
    site_key: str,
    catalogue: Sequence[QuantumSourceCandidate],
) -> tuple[MagneticCounterpart, ...]:
    """Return the magnetic counterparts of the relaxed site ``site_key``.

    :func:`~mufinder.science.energy_barriers.magnetic_counterparts` for the site's cell
    and charge state; a counterpart is in the catalogue when a ``catalogue`` site of
    the same charge state, relaxed from the same host in the same cell, is at it.
    Empty when there is no host or no such site, or the symmetry cannot be determined.
    """

    if document is None or not site_key:
        return ()
    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    site = quantum_source_candidate_by_key(document, site_key)
    if host is None or site is None or site.structure.parent_structure_id != host.id:
        return ()
    charge_state = charge_state_for_job(site.job)
    catalogued = [
        candidate.structure
        for candidate in catalogue
        if candidate.key != site.key
        and candidate.structure.parent_structure_id == host.id
        and charge_state_for_job(candidate.job) == charge_state
    ]
    try:
        return magnetic_counterparts(
            pristine_structure=host,
            site_structure=site.structure,
            catalogue_structures=catalogued,
            charge_state=charge_state,
        )
    except ValueError:  # EnergyBarrierError, or a malformed host or site cell
        return ()


_ENDPOINT_FIELDS = ("site", "run", "job", "structure")


def _stored_endpoint(
    document: ProjectDocument,
    site: MuonSite,
    run: CalculationRun,
    job: Job,
    structure: Structure,
) -> QuantumSourceCandidate:
    key = quantum_source_key(document, site, job)
    return QuantumSourceCandidate(
        key=key,
        site=site,
        run=run,
        job=job,
        structure=structure,
        total_energy_eV=site.total_energy_eV
        if key == str(site.id)
        else total_energy_for_job(document, job.id),
    )


def eligible_energy_barrier_source_candidates(
    document: ProjectDocument | None,
) -> list[EnergyBarrierSourceCandidate]:
    """Rebuild the generated diffusion paths whose endpoint records still exist.

    Each serialized source from :func:`energy_barrier_generated_sources` is
    resolved against the document; a source with a missing or malformed id, a
    deleted site, run, job or structure, or an unreadable path is skipped.
    """

    if document is None:
        return []
    stores = {
        "site": document.sites,
        "run": document.runs,
        "job": document.jobs,
        "structure": document.structures,
    }
    candidates: list[EnergyBarrierSourceCandidate] = []
    for raw_source in energy_barrier_generated_sources(document):
        ids = {
            (side, field): uuid_from_source(raw_source, f"{side}_{field}_id")
            for side in ("reactant", "product")
            for field in _ENDPOINT_FIELDS
        }
        if any(value is None for value in ids.values()):
            continue
        records = {
            (side, field): stores[field].get(record_id) for (side, field), record_id in ids.items()
        }
        if any(value is None for value in records.values()):
            continue
        try:
            path_index = int(raw_source.get("path_index", 1))
            path = MuonPath(
                start_fractional=fractional_triplet_from_source(
                    raw_source, "path_start_fractional"
                ),
                end_fractional=fractional_triplet_from_source(raw_source, "path_end_fractional"),
                length_ang=float(raw_source.get("path_length_ang", 0.0)),
            )
        except (TypeError, ValueError):
            continue
        endpoints = {
            side: _stored_endpoint(
                document,
                records[(side, "site")],
                records[(side, "run")],
                records[(side, "job")],
                records[(side, "structure")],
            )
            for side in ("reactant", "product")
        }
        candidates.append(
            EnergyBarrierSourceCandidate(
                key=str(raw_source.get("key", "")).strip(),
                reactant=endpoints["reactant"],
                product=endpoints["product"],
                path=path,
                path_index=path_index,
            )
        )
    return candidates


def energy_barrier_source_stale_reason(
    document: ProjectDocument | None,
    source: Mapping[str, object],
) -> str:
    """Return why a generated diffusion path cannot be submitted as an NEB job, else ``""``.

    Checks both an explicit stored ``stale_reason`` and whether either endpoint
    site has been reclassified as a transition state in the path's charge state.
    """

    explicit = str(source.get("stale_reason") or "").strip()
    if explicit:
        return explicit
    if document is None:
        return ""
    src_charge = canonical_charge_state(str(source.get("charge_state") or ""))
    for side in ("reactant", "product"):
        site_id = uuid_from_source(source, f"{side}_site_id")
        site = document.sites.get(site_id) if site_id is not None else None
        if site is None:
            continue
        job_id = uuid_from_source(source, f"{side}_job_id")
        job = document.jobs.get(job_id) if job_id is not None else None
        charge = charge_state_for_job(job) or src_charge or site_key_charge_state(document, site)
        if charge is not None and is_transition_state_for_charge(site, charge):
            return "Reclassified as a transition state."
    return ""


def _bound_energy_barrier_job_keys(document: ProjectDocument) -> set[str]:
    bound: set[str] = set()
    for definition in document.calculations.values():
        if definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS:
            continue
        mapping = definition.parameters.get("job_ids_by_label")
        if not isinstance(mapping, Mapping):
            continue
        for key, raw_job_id in mapping.items():
            job_id = uuid_or_none(raw_job_id)
            if job_id is not None and job_id in document.jobs:
                bound.add(str(key).strip())
    return bound


def energy_barrier_neb_source_candidates(
    document: ProjectDocument | None,
    *,
    include_stale: bool = False,
) -> list[EnergyBarrierNebCandidate]:
    """Return every keyed generated path for NEB state and submission, sorted by key.

    By default (``include_stale=False``), unsubmitted paths whose endpoint was
    reclassified as a transition state or that carry a ``stale_reason`` are
    excluded so they cannot be submitted, while paths that already bind a job
    remain included so existing running/completed/failed job statuses are
    preserved in table views (check :func:`energy_barrier_source_stale_reason`
    for their stale status).
    """

    if document is None:
        return []
    bound_keys = _bound_energy_barrier_job_keys(document)
    candidates: list[EnergyBarrierNebCandidate] = []
    for source in energy_barrier_generated_sources(document):
        key = str(source.get("key", "")).strip()
        if not key:
            continue
        if (
            not include_stale
            and key not in bound_keys
            and energy_barrier_source_stale_reason(document, source)
        ):
            continue
        candidates.append(EnergyBarrierNebCandidate(key=key, source=source))
    return sorted(candidates, key=lambda item: item.key)


def serialize_energy_barrier_neb_sources(
    document: ProjectDocument | None,
    keys: Iterable[str],
) -> list[dict[str, object]]:
    """Return copies of the generated-path sources ``keys`` name, in that order."""

    candidates_by_key = {
        candidate.key: candidate for candidate in energy_barrier_neb_source_candidates(document)
    }
    return [dict(candidates_by_key[key].source) for key in keys if key in candidates_by_key]


def energy_barrier_neb_sources_by_job_id(
    document: ProjectDocument | None,
    definitions: Iterable[CalculationDefinition],
) -> dict[UUID, dict[str, object]]:
    """Map each NEB job ``definitions`` bind back to its generated-path source."""

    sources_by_key = {
        str(source.get("key", "")).strip(): source
        for source in energy_barrier_generated_sources(document)
    }
    by_job_id: dict[UUID, dict[str, object]] = {}
    for definition in definitions:
        mapping = definition.parameters.get("job_ids_by_label", {})
        if not isinstance(mapping, dict):
            continue
        for key, raw_job_id in mapping.items():
            source = sources_by_key.get(str(key).strip())
            if source is None or not isinstance(raw_job_id, str):
                continue
            try:
                by_job_id[UUID(raw_job_id)] = source
            except ValueError:
                continue
    return by_job_id


def completed_energy_barrier_neb_candidates(
    document: ProjectDocument | None,
) -> list[EnergyBarrierCompletedNebCandidate]:
    """Return every NEB result whose run and job exist, sorted by job label."""

    if document is None:
        return []
    candidates: list[EnergyBarrierCompletedNebCandidate] = []
    for result in document.results.values():
        if result.result_type != NUDGED_ELASTIC_BAND_CALC_TYPE:
            continue
        run = (
            document.runs.get(result.calculation_run_id)
            if result.calculation_run_id is not None
            else None
        )
        job = document.jobs.get(run.job_id) if run is not None and run.job_id is not None else None
        if run is None or job is None:
            continue
        candidates.append(
            EnergyBarrierCompletedNebCandidate(
                key=str(result.id),
                run=run,
                job=job,
                result=result,
            )
        )
    return sorted(candidates, key=lambda item: (item.job.label, item.key))


def energy_barrier_source_site_labels(
    document: ProjectDocument | None,
    source: Mapping[str, object] | None,
) -> tuple[str, str] | None:
    """Return a generated path's initial and final site labels, if both are known."""

    if source is None or document is None:
        return None
    labels: list[str] = []
    for field in ("reactant_site_id", "product_site_id"):
        site_id = uuid_from_source(source, field)
        site = document.sites.get(site_id) if site_id is not None else None
        labels.append((site.label or "").strip() if site is not None else "")
    return (labels[0], labels[1]) if all(labels) else None


def energy_barrier_neb_result_path_label(
    document: ProjectDocument | None,
    candidate: EnergyBarrierCompletedNebCandidate,
    source: Mapping[str, object] | None,
) -> str:
    """Describe a completed NEB result as ``initial → final``, else by its job label."""

    labels = energy_barrier_source_site_labels(document, source)
    return f"{labels[0]} → {labels[1]}" if labels is not None else candidate.job.label


def neb_barrier_energies(
    data: Mapping[str, object],
) -> tuple[float | None, float | None, float | None]:
    """Return a NEB payload's (forward barrier, reverse barrier, endpoint ΔE) in eV.

    All three derive from the persisted per-image energies; a result without
    ``image_energies_eV`` falls back to the stored forward barrier, with the
    other two ``None``.
    """

    energies_payload = data.get("image_energies_eV")
    energies: list[float] = []
    if isinstance(energies_payload, (list, tuple)):
        try:
            energies = [float(value) for value in energies_payload]
        except (TypeError, ValueError):
            energies = []
    if len(energies) >= 2:
        peak = max(energies)
        return peak - energies[0], peak - energies[-1], energies[-1] - energies[0]
    try:
        return float(data["barrier_height_eV"]), None, None  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError):
        return None, None, None


# --- completed relaxations ----------------------------------------------------


def coerce_fractional_triplet(value: object) -> tuple[float, float, float] | None:
    """Return ``value`` as three floats, or ``None`` when it is not a numeric triplet."""

    return float_triplet_or_none(value)


#: Row settings that change a relaxation's total energy, so relaxations that
#: differ in any of them are different calculations.
RELAXATION_ENERGY_PARAMETERS = (
    "cut_off_energy",
    "basis_precision",
    "kpoint_mp_grid",
    "kpoint_mp_spacing",
    "kpoints_list",
    "hubbard_u",
    "xc_functional",
    "spin_polarized",
)


def muon_relaxation_rows_by_job(document: ProjectDocument) -> dict[UUID, Mapping[str, object]]:
    """Map each bound muon-relaxation job to the row it ran, from the newest definition."""

    rows_by_job: dict[UUID, Mapping[str, object]] = {}
    for definition in definitions_for_stage(
        document, WorkflowStage.MUON_RELAXATION, calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE
    ):
        configuration = definition.parameters.get("configuration")
        rows = configuration.get("rows") if isinstance(configuration, Mapping) else None
        for entry in rows if isinstance(rows, list) else []:
            if not isinstance(entry, Mapping):
                continue
            label = str(entry.get("label", "")).strip()
            charge_state = (
                canonical_charge_state(str(entry.get("charge_state") or ""))
                or POSITIVE_MUON_CHARGE_STATE
            )
            job = muon_relaxation_job_for_row(document, definition, label, charge_state)
            if label and job is not None:
                rows_by_job.setdefault(job.id, entry)
    return rows_by_job


def _relaxation_result_data(
    document: ProjectDocument, candidate: PhononSourceCandidate | None
) -> Mapping[str, object]:
    if not isinstance(candidate, QuantumSourceCandidate) or candidate.run.result_id is None:
        return {}
    result = document.results.get(candidate.run.result_id)
    return result.data if result is not None and isinstance(result.data, Mapping) else {}


def relaxation_muon_constraint(
    document: ProjectDocument,
    candidate: PhononSourceCandidate | None,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]] | None = None,
) -> Literal["", "symmetry", "fixed"]:
    """How ``candidate``'s relaxation held the muon: ``"symmetry"``, ``"fixed"`` or ``""``.

    The run's own result records the constraint of the row that wrote it (a
    row whose constraint changes later no longer binds that run). A run that
    records none (an imported or older run) falls back to its bound row
    (``relax_rows_by_job``, :func:`muon_relaxation_rows_by_job`). An unrelaxed
    source has none.
    """

    if not isinstance(candidate, QuantumSourceCandidate):
        return ""
    data = _relaxation_result_data(document, candidate)
    if "muon_constraint" in data:
        mode = str(data.get("muon_constraint") or "")
    else:
        rows = (
            relax_rows_by_job
            if relax_rows_by_job is not None
            else muon_relaxation_rows_by_job(document)
        )
        mode = str(rows.get(candidate.job.id, {}).get("muon_constraint") or "")
    mode = mode.strip().lower()
    if mode == "symmetry":
        return "symmetry"
    if mode == "fixed":
        return "fixed"
    return ""


def relaxation_held_muon_by_symmetry(
    document: ProjectDocument, candidate: PhononSourceCandidate | None
) -> bool:
    """Whether ``candidate``'s converged relaxation held the muon on a symmetry element.

    Only the run's own result counts: it must record a workflow-owned
    ``muon_constraint`` of ``"symmetry"``, and the run must have completed and
    converged (``convergence_achieved``, or the result's ``geom_converged``).
    The row's current settings and the hop's symmetry now are never read. Such
    a geometry counts as force-checked though it records no unconstrained
    force: across the element the force is zero by symmetry if the host kept
    that symmetry, which is assumed and not checked.
    """

    if not isinstance(candidate, QuantumSourceCandidate):
        return False
    data = _relaxation_result_data(document, candidate)
    run = candidate.run
    return (
        run.status == JobStatus.COMPLETED
        and (run.convergence_achieved is True or data.get("geom_converged") is True)
        and data.get("workflow_owns_ionic_constraints") is True
        and str(data.get("muon_constraint") or "").strip().lower() == "symmetry"
    )


def _stored_supercell_matrix(entry: Mapping[str, object]) -> list[list[float]] | None:
    raw = entry.get("supercell_matrix")
    if not isinstance(raw, list) or len(raw) != 3:
        return None
    try:
        return [[float(value) for value in row] for row in raw]  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None


def host_muon_position_from_relaxed_structure(
    structure: Structure, entry: Mapping[str, object] | None
) -> tuple[float, float, float] | None:
    """Return the relaxed muon's host-cell position, read from its relaxed supercell.

    The relaxed structure is the supercell the row ran in, so its ``H:mu``
    fractional coordinate is mapped to the host cell with the supercell matrix
    the row stores (no matrix: the row ran in the host cell). ``None`` when
    the row is unknown or the cell holds no muon: the position is unavailable.
    """

    if entry is None:
        return None
    supercell_position = muon_fractional_position_from_cell(structure)
    if supercell_position is None:
        return None
    matrix = _stored_supercell_matrix(entry)
    host = (
        supercell_position
        if matrix is None
        else lattice_frac_to_cart(supercell_position, matrix)  # row vector times the matrix
    )
    folded = wrap_fractional(host)
    return (float(folded[0]), float(folded[1]), float(folded[2]))


def _comparable_value(value: object) -> object:
    if isinstance(value, ValueWithUnit):
        return (round(float(value.value), 12), value.unit.strip().casefold())
    if isinstance(value, Mapping):
        if "value" in value and "unit" in value and len(value) == 2:
            try:
                return (round(float(value["value"]), 12), str(value["unit"]).strip().casefold())
            except (TypeError, ValueError):
                pass
        return tuple(
            sorted((str(k).strip().casefold(), _comparable_value(v)) for k, v in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_comparable_value(item) for item in value)
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, bool) or value is None:
        return value
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)


def relaxation_calculation_key(
    entry: Mapping[str, object] | None, structure: Structure
) -> tuple[object, ...]:
    """Return what must match for two relaxations' total energies to be comparable.

    ``(composition, supercell, settings)``: the relaxed cell's composition,
    which separates supercells of different sizes, then the supercell matrix
    and the energy-defining settings (:data:`RELAXATION_ENERGY_PARAMETERS`)
    the row stores, both ``None`` when the row is unknown. A row stores only
    the settings it overrides, so a setting given explicitly and the same value
    inherited from the project defaults compare as different.
    """

    composition = tuple(sorted(Counter(structure.species).items()))
    if entry is None:
        return (composition, None, None)
    values = entry.get("parameter_values")
    parameters = values if isinstance(values, Mapping) else {}
    return (
        composition,
        ("supercell", _comparable_value(_stored_supercell_matrix(entry))),
        tuple(
            (name, _comparable_value(parameters.get(name))) for name in RELAXATION_ENERGY_PARAMETERS
        ),
    )


def mixes_calculations(sources: Iterable[CompletedRelaxationAnalysisSource]) -> bool:
    """Return whether ``sources`` come from more than one comparable calculation.

    Cells are compared for every source; the supercell and settings only
    between sources whose rows are known (:func:`relaxation_calculation_key`).
    """

    keys = [source.calculation for source in sources if len(source.calculation) == 3]
    return any(len({key[part] for key in keys if key[part] is not None}) > 1 for part in range(3))


_IDENTITY_SUPERCELL_KEY = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _normalized_supercell_key(raw: object) -> object:
    if raw is None:
        return _IDENTITY_SUPERCELL_KEY
    return raw


_OBSERVED_PARAM_ENERGY_EVIDENCE_KEYS = frozenset(
    {
        "cut_off_energy",
        "basis_precision",
        "xc_functional",
    }
)


@dataclass(frozen=True, slots=True)
class _ObservedInputParameters:
    parsed_param: bool
    parsed_cell: bool
    param_values: dict[str, object]
    cell_values: dict[str, object]
    #: ``None`` when the files do not settle it (:func:`established_spin_polarization`).
    established_spin: bool | None = None


def _normalize_cell_block_token(token: object) -> object:
    if isinstance(token, str):
        stripped = token.strip()
        try:
            numeric = float(stripped)
        except ValueError:
            return stripped.casefold()
        if math.isfinite(numeric):
            return _comparable_value(numeric)
        return stripped.casefold()
    return _comparable_value(token)


def observed_input_settings(
    job: Job, output_directory: Callable[[Job], Path | None]
) -> dict[str, object]:
    """The settings ``job``'s own ``.param`` and ``.cell`` give, in their comparable form.

    The comparability check's reading of the files, ``.param`` then ``.cell``
    settings in one mapping; empty when there are none.
    """

    observed = _observed_comparability_parameters(job, output_directory)
    return {**observed.param_values, **observed.cell_values}


def observed_input_files(
    job: Job, output_directory: Callable[[Job], Path | None]
) -> tuple[bool, bool]:
    """Whether ``job``'s own ``.param`` and ``.cell`` were found and could be read."""

    observed = _observed_comparability_parameters(job, output_directory)
    return observed.parsed_param, observed.parsed_cell


def _observed_comparability_parameters(
    job: Job,
    output_directory: Callable[[Job], Path | None],
    *,
    cell_records_spins: bool = True,
) -> _ObservedInputParameters:
    """Read ``job``'s ``.param`` and ``.cell`` for the comparability check.

    ``cell_records_spins`` is ``False`` for an imported run: the import renders
    its ``.cell`` without the run's ``SPIN=`` tokens, so their absence shows nothing.
    """

    output_dir = output_directory(job)
    if output_dir is None:
        return _ObservedInputParameters(False, False, {}, {})

    seed_name = job_seed_name(job, output_directory)
    cell_path = output_dir / f"{seed_name}.cell"
    parsed_cell: ParsedCell | None = None
    cell_values: dict[str, object] = {}
    if cell_path.is_file():
        try:
            parsed_cell = parse_cell_file(cell_path)
        except (CellParseError, OSError, ValueError):
            parsed_cell = None
        if parsed_cell is not None:
            cell_file = parsed_cell.cell_file
            if cell_file.kpoint_mp_grid is not None:
                cell_values["kpoint_mp_grid"] = _comparable_value(
                    tuple(int(component) for component in cell_file.kpoint_mp_grid)
                )
            if cell_file.kpoint_mp_spacing is not None:
                cell_values["kpoint_mp_spacing"] = _comparable_value(cell_file.kpoint_mp_spacing)
            if cell_file.kpoints_list:
                cell_values["kpoints_list"] = _comparable_value(
                    tuple(
                        (tuple(float(c) for c in kp.coordinates), float(kp.weight))
                        for kp in cell_file.kpoints_list
                    )
                )
            if cell_file.species_pot:
                cell_values["species_pot"] = tuple(
                    sorted(
                        (sp.species.strip().casefold(), sp.potential.strip())
                        for sp in cell_file.species_pot
                    )
                )
            for block in cell_file.blocks:
                if block.name.strip().casefold() == "hubbard_u":
                    normalized_rows = tuple(
                        sorted(
                            tuple(_normalize_cell_block_token(tok) for tok in row)
                            for row in block.rows
                        )
                    )
                    cell_values["hubbard_u"] = (
                        block.unit.strip().casefold() if block.unit else "",
                        normalized_rows,
                    )
                    break
            for scalar in cell_file.scalars:
                if scalar.name.strip().casefold() == "kpoint_mp_offset":
                    cell_values["kpoint_mp_offset"] = _comparable_value(scalar.value)
                    break

    param_path = output_dir / f"{seed_name}.param"
    assignments: dict[str, object] | None = None
    param_values: dict[str, object] = {}
    if param_path.is_file():
        try:
            assignments = parse_param_assignments(param_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            assignments = None
        if assignments is not None:
            if assignments.get("cut_off_energy") is not None:
                param_values["cut_off_energy"] = _comparable_value(assignments["cut_off_energy"])
            if assignments.get("basis_precision") is not None:
                param_values["basis_precision"] = _comparable_value(assignments["basis_precision"])
            if assignments.get("xc_functional") is not None:
                param_values["xc_functional"] = _comparable_value(assignments["xc_functional"])
            param_values["spin_polarized"] = _comparable_value(
                run_is_spin_polarized(
                    assignments,
                    parsed_cell.atomic_spins if parsed_cell is not None else None,
                )
            )

    return _ObservedInputParameters(
        parsed_param=assignments is not None,
        parsed_cell=parsed_cell is not None,
        param_values=param_values,
        cell_values=cell_values,
        established_spin=(
            established_spin_polarization(
                assignments,
                parsed_cell.atomic_spins if parsed_cell is not None else None,
                atomic_spins_read=(
                    cell_records_spins and parsed_cell is not None and parsed_cell.atomic_spins_read
                ),
            )
            if assignments is not None
            else None
        ),
    )


def _inputs_settle_stored_spin_difference(
    runs: Sequence[tuple[Job, object, _ObservedInputParameters]],
    input_owners: JobInputOwners,
) -> bool:
    """Whether the runs' own inputs show one spin treatment behind differing stored values.

    ``runs`` pairs each job with the ``spin_polarized`` its row stores (``None``
    when omitted) and its observed inputs. Every run's inputs must establish the
    same treatment, contradict no stored value, and still be that run's own.
    """

    if len({observed.established_spin for _job, _stored, observed in runs}) != 1:
        return False
    if any(
        observed.established_spin is None
        or (stored is not None and stored != observed.established_spin)
        for _job, stored, observed in runs
    ):
        return False
    return all(input_owners.owns(job) for job, _stored, _observed in runs)


def compare_relaxation_comparability(
    document: ProjectDocument,
    candidates: Sequence[QuantumSourceCandidate],
    *,
    output_directory: Callable[[Job], Path | None] | None = None,
    input_owners: JobInputOwners | None = None,
) -> RelaxationComparability:
    """Check whether all relaxed ``candidates`` have fully comparable DFT total energies.

    Enforces matching host structure, muon charge state, cell composition,
    lattice vectors, supercell matrix, and every setting in
    :data:`RELAXATION_ENERGY_PARAMETERS` (via :func:`relaxation_calculation_key`),
    plus observed ``.cell``/``.param`` parameters when ``output_directory`` is supplied.
    Requires verified relaxation settings evidence (a relaxation definition row
    or readable input files) for every candidate before declaring comparability.

    Rows that store ``spin_polarized`` differently, such as omitted against
    ``False``, still compare equal when every run's own inputs establish the same
    effective spin polarisation and contradict no stored value. Pass one
    ``input_owners`` to every comparison of one read of the project, so whose
    inputs a folder holds is looked up once.
    """

    rows_by_job = muon_relaxation_rows_by_job(document)
    calc_keys: dict[str, tuple[object, ...]] = {
        candidate.key: relaxation_calculation_key(
            rows_by_job.get(candidate.job.id), candidate.structure
        )
        for candidate in candidates
    }
    if len(candidates) <= 1:
        return RelaxationComparability(comparable=True, reasons=(), calculation_keys=calc_keys)

    reasons: list[str] = []

    host_ids = {
        candidate.structure.parent_structure_id or candidate.site.source_structure_id
        for candidate in candidates
        if (candidate.structure.parent_structure_id or candidate.site.source_structure_id)
        is not None
    }
    if len(host_ids) > 1:
        reasons.append("Host structures differ between relaxations.")

    charges = {charge_state_for_job(candidate.job) for candidate in candidates}
    if len(charges) > 1:
        reasons.append("Muon charge states differ between relaxations.")

    compositions = {calc_keys[candidate.key][0] for candidate in candidates}
    if len(compositions) > 1:
        reasons.append("Supercell compositions differ between relaxations.")

    lattices = [
        np.asarray(candidate.structure.lattice_vectors, dtype=float) for candidate in candidates
    ]
    if all(lat.shape == (3, 3) for lat in lattices):
        ref_lat = lattices[0]
        if any(not np.allclose(ref_lat, lat, atol=1e-3) for lat in lattices[1:]):
            reasons.append("Supercell lattice vectors differ between relaxations.")

    entries = [rows_by_job.get(candidate.job.id) for candidate in candidates]
    observed_list = [
        _observed_comparability_parameters(
            candidate.job,
            output_directory,
            cell_records_spins=entry is None or not entry.get("imported"),
        )
        if output_directory is not None
        else _ObservedInputParameters(False, False, {}, {})
        for candidate, entry in zip(candidates, entries, strict=True)
    ]
    has_row = [entry is not None for entry in entries]
    has_disk = [
        obs.parsed_param and bool(set(obs.param_values) & _OBSERVED_PARAM_ENERGY_EVIDENCE_KEYS)
        for obs in observed_list
    ]

    all_have_rows = all(has_row)
    all_have_disk = all(has_disk)
    if not all_have_rows and not all_have_disk:
        reasons.append(
            "Relaxation calculation settings are unavailable for one or more sites; "
            "comparability cannot be verified."
        )

    known_entries = [entry for entry in entries if entry is not None]
    if len(known_entries) >= 2:
        supercells = {
            _normalized_supercell_key(calc_keys[candidate.key][1][1])
            for candidate, entry in zip(candidates, entries, strict=True)
            if entry is not None and isinstance(calc_keys[candidate.key][1], tuple)
        }
        if len(supercells) > 1:
            reasons.append("Supercell matrices differ between relaxations.")

        stored_settings = [
            (candidate.job, dict(calc_keys[candidate.key][2]), observed)
            for candidate, entry, observed in zip(candidates, entries, observed_list, strict=True)
            if entry is not None and isinstance(calc_keys[candidate.key][2], tuple)
        ]
        differing_params = [
            name
            for name in RELAXATION_ENERGY_PARAMETERS
            if len({settings.get(name) for _job, settings, _observed in stored_settings}) > 1
        ]
        if (
            "spin_polarized" in differing_params
            and output_directory is not None
            and _inputs_settle_stored_spin_difference(
                [
                    (job, settings.get("spin_polarized"), observed)
                    for job, settings, observed in stored_settings
                ],
                input_owners or JobInputOwners(document, output_directory),
            )
        ):
            differing_params.remove("spin_polarized")
        if differing_params:
            reasons.append(f"Relaxation parameters differ: {', '.join(differing_params)}.")

    if output_directory is not None:
        differing_obs: list[str] = []
        with_param = [obs.param_values for obs in observed_list if obs.parsed_param]
        if len(with_param) >= 2:
            param_keys = sorted({key for values in with_param for key in values})
            for key in param_keys:
                if len({values.get(key) for values in with_param}) > 1:
                    differing_obs.append(key)
        with_cell = [obs.cell_values for obs in observed_list if obs.parsed_cell]
        if len(with_cell) >= 2:
            cell_keys = sorted({key for values in with_cell for key in values})
            for key in cell_keys:
                if len({values.get(key) for values in with_cell}) > 1:
                    differing_obs.append(key)
        if differing_obs:
            unique_diff = list(dict.fromkeys(differing_obs))
            reasons.append(
                f"Observed relaxation input parameters differ: {', '.join(unique_diff)}."
            )

    return RelaxationComparability(
        comparable=not reasons,
        reasons=tuple(reasons),
        calculation_keys=calc_keys,
    )


def phonon_result_source_state(
    candidate: PhononSourceCandidate,
    definition: CalculationDefinition | None,
    phonon_job: Job,
    result: Result | None,
) -> PhononZpeSource:
    """Return :class:`PhononZpeSource` for ``candidate``'s bound ``phonon_job`` and ``result``.

    Cross-checks both the mutable definition mappings and any provenance
    recorded directly on ``result.data`` (``source_geometry_fingerprint`` and
    ``source_relaxation_run_id``); conflicting provenance between the row and
    the result is rejected as :attr:`PhononZpeSource.EARLIER`.
    """

    recorded_runs = (
        definition.parameters.get(PHONON_SOURCE_RUN_MAPPING) if definition is not None else None
    )
    recorded_fps = (
        definition.parameters.get(PHONON_SOURCE_FINGERPRINT_MAPPING)
        if definition is not None
        else None
    )
    raw_row_run = recorded_runs.get(candidate.key) if isinstance(recorded_runs, Mapping) else None
    raw_row_fp = recorded_fps.get(candidate.key) if isinstance(recorded_fps, Mapping) else None
    row_run = raw_row_run.strip() if isinstance(raw_row_run, str) else ""
    row_fp = raw_row_fp.strip() if isinstance(raw_row_fp, str) else ""

    data = result.data if result is not None and isinstance(result.data, Mapping) else {}
    raw_result_run = data.get("source_relaxation_run_id")
    raw_result_fp = data.get("source_geometry_fingerprint")
    result_run = raw_result_run.strip() if isinstance(raw_result_run, str) else ""
    result_fp = raw_result_fp.strip() if isinstance(raw_result_fp, str) else ""

    if row_fp and result_fp and row_fp != result_fp:
        return PhononZpeSource.EARLIER
    if row_run and result_run and row_run != result_run:
        return PhononZpeSource.EARLIER

    effective_run = result_run or row_run or None
    effective_fp = result_fp or row_fp or None
    result_is_unrelaxed = bool(
        data.get("source_unrelaxed_transition_state") or data.get("unrelaxed_estimate")
    )
    return phonon_zpe_source_state(
        candidate,
        phonon_job,
        effective_run,
        recorded_geometry_fingerprint=effective_fp,
        result_is_unrelaxed=result_is_unrelaxed,
    )


@dataclass(frozen=True, slots=True)
class TransitionStateHessianAssessment:
    """Consistent provenance and Hessian verdict for a transition state's phonon result."""

    source_state: PhononZpeSource
    verdict: HessianSaddleVerdict
    effective_force_eV_per_A: float | None = None


def evaluate_transition_state_hessian(
    candidate: PhononSourceCandidate | None,
    definition: CalculationDefinition | None,
    phonon_job: Job | None,
    result: Result,
    *,
    relaxation_force_eV_per_A: float | None = None,
    relaxation_force_tol_eV_per_A: float | None = None,
) -> TransitionStateHessianAssessment:
    """Classify a transition state's completed phonon result from its own provenance.

    Uses :func:`phonon_result_source_state` to decide whether ``result`` confirms
    ``candidate``'s current geometry. When ``candidate`` or ``phonon_job`` is
    missing, ``source_state`` is :attr:`PhononZpeSource.UNCONFIRMED` (never
    :attr:`PhononZpeSource.CURRENT`). Any force/tolerance recorded directly on
    ``result.data`` always wins; current relaxation force/tolerance or current
    unrelaxed status is only combined when ``source_state`` is
    :attr:`PhononZpeSource.CURRENT`, so earlier or unconfirmed Hessians are
    never re-classified with a later relaxation's force.
    """

    phonon_data = result.data if isinstance(result.data, Mapping) else {}
    raw_pf = parse_numeric(phonon_data.get("unconstrained_muon_force_eV_per_A"))
    phonon_force = float(raw_pf) if raw_pf is not None and math.isfinite(raw_pf) else None
    raw_ptol = parse_numeric(phonon_data.get("geom_force_tol_eV_per_A"))
    phonon_tol = (
        float(raw_ptol)
        if raw_ptol is not None and math.isfinite(raw_ptol) and raw_ptol > 0.0
        else None
    )
    result_is_unrelaxed = bool(
        phonon_data.get("source_unrelaxed_transition_state")
        or phonon_data.get("unrelaxed_estimate")
        or phonon_data.get("source_unrelaxed")
    )
    source_state = (
        phonon_result_source_state(candidate, definition, phonon_job, result)
        if candidate is not None and phonon_job is not None
        else PhononZpeSource.UNCONFIRMED
    )
    geometry_matches = source_state is PhononZpeSource.CURRENT
    valid_relax_force = (
        float(relaxation_force_eV_per_A)
        if relaxation_force_eV_per_A is not None and math.isfinite(float(relaxation_force_eV_per_A))
        else None
    )
    valid_relax_tol = (
        float(relaxation_force_tol_eV_per_A)
        if relaxation_force_tol_eV_per_A is not None
        and math.isfinite(float(relaxation_force_tol_eV_per_A))
        and float(relaxation_force_tol_eV_per_A) > 0.0
        else None
    )
    force_override = valid_relax_force if geometry_matches and phonon_force is None else None
    tol_override = valid_relax_tol if geometry_matches and phonon_tol is None else None
    if geometry_matches:
        effective_force = phonon_force if phonon_force is not None else force_override
        verdict_is_unrelaxed = (
            isinstance(candidate, UnrelaxedTransitionStateSource) or result_is_unrelaxed
        )
    else:
        effective_force = None
        verdict_is_unrelaxed = result_is_unrelaxed
    verdict = evaluate_hessian_saddle_verdict(
        phonon_data,
        is_unrelaxed=verdict_is_unrelaxed,
        unconstrained_muon_force_eV_per_A=force_override,
        force_tolerance_eV_per_A=tol_override,
    )
    return TransitionStateHessianAssessment(
        source_state=source_state,
        verdict=verdict,
        effective_force_eV_per_A=effective_force,
    )


@dataclass(frozen=True, slots=True)
class _ResolvedZpe:
    zpe_eV: float | None
    scope: PhononScopeName | None
    result: Result | None
    source_state: PhononZpeSource | None
    result_is_unrelaxed: bool


def _resolve_candidate_zpe(
    document: ProjectDocument,
    newest_phonons: Mapping[UUID, Result],
    candidate: PhononSourceCandidate,
) -> _ResolvedZpe:
    definition, job, result = find_phonon_job_for_source_key(
        document, candidate.key, completed_results=newest_phonons
    )
    if job is None or result is None:
        return _ResolvedZpe(None, None, None, None, False)
    data = result.data if isinstance(result.data, Mapping) else {}
    scope = phonon_scope_from_result_data(data)
    result_is_unrelaxed = bool(
        data.get("source_unrelaxed_transition_state") or data.get("unrelaxed_estimate")
    )
    state = phonon_result_source_state(candidate, definition, job, result)
    if state is not PhononZpeSource.CURRENT:
        return _ResolvedZpe(None, scope, result, state, result_is_unrelaxed)
    zpe = parse_numeric(data.get("muon_zpe_total_eV"))
    if zpe is not None and not math.isfinite(zpe):
        zpe = None
    return _ResolvedZpe(zpe, scope, result, state, result_is_unrelaxed)


def _stale_zpe_note(role_label: str, resolved: _ResolvedZpe) -> str | None:
    if resolved.source_state is PhononZpeSource.EARLIER:
        if resolved.result_is_unrelaxed:
            data = resolved.result.data if resolved.result is not None else {}
            geometry = (
                "a converged NEB peak"
                if data.get(SOURCE_CONVERGED_NEB_PEAK_KEY)
                else "an unrelaxed pre-screen"
            )
            return (
                f"{role_label} ZPE was excluded because it came from {geometry} "
                "rather than the current relaxed geometry."
            )
        return (
            f"{role_label} ZPE was excluded because its phonon calculation ran on an earlier "
            "geometry or relaxation run."
        )
    if resolved.source_state is PhononZpeSource.UNCONFIRMED:
        return (
            f"{role_label} ZPE was excluded because its phonon provenance does not confirm "
            "the current geometry."
        )
    return None


def _disqualifying_phonon_warnings(data: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        warning
        for warning in phonon_warnings_from_result_data(data)
        if warning != NON_POSITIVE_MUON_MODES_WARNING
    )


def _relaxation_force_fallback(
    document: ProjectDocument,
    candidate: PhononSourceCandidate,
    phonon_data: Mapping[str, object],
) -> tuple[float | None, float | None]:
    """Return ``(force, force_tol)`` overrides from ``candidate``'s relaxation result when absent on ``phonon_data``."""

    if isinstance(candidate, UnrelaxedTransitionStateSource):
        return None, None
    relax_result = (
        document.results.get(candidate.run.result_id)
        if candidate.run.result_id is not None
        else None
    )
    relax_data = (
        relax_result.data
        if relax_result is not None and isinstance(relax_result.data, Mapping)
        else {}
    )
    phonon_force = parse_numeric(phonon_data.get("unconstrained_muon_force_eV_per_A"))
    force_override: float | None = None
    if phonon_force is None or not math.isfinite(phonon_force):
        relax_force = parse_numeric(relax_data.get("unconstrained_muon_force_eV_per_A"))
        if relax_force is not None and math.isfinite(relax_force):
            force_override = float(relax_force)

    phonon_tol = parse_numeric(phonon_data.get("geom_force_tol_eV_per_A"))
    tol_override: float | None = None
    if phonon_tol is None or not math.isfinite(phonon_tol) or phonon_tol <= 0.0:
        relax_tol = parse_numeric(relax_data.get("geom_force_tol_eV_per_A"))
        if relax_tol is not None and math.isfinite(relax_tol) and relax_tol > 0.0:
            tol_override = float(relax_tol)
    return force_override, tol_override


def _validate_endpoint_zpe(
    role_label: str,
    resolved: _ResolvedZpe,
    *,
    force_override: float | None = None,
    tol_override: float | None = None,
    held_by_symmetry: bool = False,
) -> tuple[_ResolvedZpe, str | None]:
    """Validate that an endpoint ZPE comes from a valid 3-positive-mode equilibrium minimum.

    A note that excludes it names the Hessian in the Energy Barriers page's words
    (:func:`~mufinder.services.hessian_wording.hessian_verdict_wording`).
    """

    if resolved.zpe_eV is None or resolved.result is None:
        return resolved, None
    data = resolved.result.data if isinstance(resolved.result.data, Mapping) else {}
    rejected = _ResolvedZpe(
        None,
        resolved.scope,
        resolved.result,
        resolved.source_state,
        resolved.result_is_unrelaxed,
    )

    bad_warnings = _disqualifying_phonon_warnings(data)
    if bad_warnings:
        return (
            rejected,
            f"{role_label} ZPE was excluded due to a phonon calculation warning: "
            f"{'; '.join(bad_warnings)}",
        )

    if has_non_positive_muon_mode(data):
        return (
            rejected,
            f"{role_label} ZPE was excluded because its muon phonon modes include a non-positive "
            "frequency (an equilibrium minimum requires 3 positive muon modes).",
        )

    raw_modes = data.get("muon_zpe_modes")
    if isinstance(raw_modes, list) and raw_modes:
        verdict = evaluate_hessian_saddle_verdict(
            data,
            is_unrelaxed=False,
            unconstrained_muon_force_eV_per_A=force_override,
            force_tolerance_eV_per_A=tol_override,
        )
        if len(verdict.muon_frequencies_cm) < 3:
            return (
                rejected,
                f"{role_label} ZPE was excluded because only {len(verdict.muon_frequencies_cm)} "
                "of 3 finite muon modes were recorded.",
            )
        if verdict.kind in (
            HessianVerdictKind.NEAR_ZERO_MODE,
            HessianVerdictKind.HOST_INSTABILITY,
            HessianVerdictKind.NON_STATIONARY_FORCE,
        ):
            return rejected, _excluded_note(
                f"{role_label} ZPE", verdict, held_by_symmetry=held_by_symmetry
            )
    else:
        force = (
            force_override
            if force_override is not None
            else parse_numeric(data.get("unconstrained_muon_force_eV_per_A"))
        )
        stored_tol = parse_numeric(data.get("geom_force_tol_eV_per_A"))
        tol = (
            tol_override
            if tol_override is not None
            else (
                float(stored_tol)
                if stored_tol is not None and math.isfinite(stored_tol) and stored_tol > 0.0
                else DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
            )
        )
        if force is not None and math.isfinite(force) and force > tol:
            return (
                rejected,
                f"{role_label} ZPE was excluded because its unconstrained muon force "
                f"|F_μ| = {force:.4f} eV/Å exceeds {tol:g} eV/Å.",
            )
    return resolved, None


def _excluded_note(
    what: str, verdict: HessianSaddleVerdict, *, held_by_symmetry: bool = False
) -> str:
    """``"{what} was excluded: its Hessian reads {status}."``, in the page's words."""

    status = hessian_verdict_wording(verdict, held_by_symmetry=held_by_symmetry)[0]
    over = (
        " (|F_μ| over tolerance)" if verdict.kind is HessianVerdictKind.NON_STATIONARY_FORCE else ""
    )
    return f"{what} was excluded: its Hessian reads {status}{over}."


def _validate_saddle_zpe(
    resolved: _ResolvedZpe | None,
    verdict: HessianSaddleVerdict | None,
    *,
    force_override: float | None = None,
    tol_override: float | None = None,
    held_by_symmetry: bool = False,
) -> tuple[_ResolvedZpe | None, str | None]:
    """Validate that a transition-state ZPE comes from a checked Hessian with one unstable mode.

    A note that excludes it names the Hessian in the Energy Barriers page's words
    (:func:`~mufinder.services.hessian_wording.hessian_verdict_wording`).
    """

    if resolved is None or resolved.zpe_eV is None or resolved.result is None:
        return resolved, None
    data = resolved.result.data if isinstance(resolved.result.data, Mapping) else {}
    rejected = _ResolvedZpe(
        None,
        resolved.scope,
        resolved.result,
        resolved.source_state,
        resolved.result_is_unrelaxed,
    )

    bad_warnings = _disqualifying_phonon_warnings(data)
    if bad_warnings:
        return (
            rejected,
            "Transition-state ZPE was excluded due to a phonon calculation warning: "
            f"{'; '.join(bad_warnings)}",
        )

    if verdict is not None:
        if verdict.kind in (
            HessianVerdictKind.LOCAL_MINIMUM,
            HessianVerdictKind.HIGHER_ORDER_SADDLE,
            HessianVerdictKind.NON_STATIONARY_FORCE,
            HessianVerdictKind.NEAR_ZERO_MODE,
            HessianVerdictKind.HOST_INSTABILITY,
        ):
            return rejected, _excluded_note(
                "Transition-state ZPE", verdict, held_by_symmetry=held_by_symmetry
            )
        if verdict.kind is HessianVerdictKind.INCOMPLETE:
            if (
                1 <= len(verdict.muon_frequencies_cm) < 3
                or "incomplete_full_spectrum" in verdict.flags
                or "acoustic_modes_unverified" in verdict.flags
            ):
                return rejected, _excluded_note("Transition-state ZPE", verdict)
        elif verdict.kind is HessianVerdictKind.CONVERGED_NEB_PEAK:
            if verdict.is_warning:
                return rejected, _excluded_note("Transition-state ZPE", verdict)
        elif verdict.kind is HessianVerdictKind.UNRELAXED_ESTIMATE:
            if 1 <= len(verdict.muon_frequencies_cm) < 3:
                return (
                    rejected,
                    "Unrelaxed transition-state ZPE was excluded because only "
                    f"{len(verdict.muon_frequencies_cm)} of 3 finite muon modes were recorded.",
                )
            if len(verdict.muon_frequencies_cm) == 3 and (
                verdict.muon_morse_index != 1
                or verdict.muon_near_zero_count > 0
                or verdict.host_imaginary_count > 0
            ):
                return rejected, _excluded_note("Unrelaxed transition-state ZPE", verdict)

    raw_modes = data.get("muon_zpe_modes")
    if not (isinstance(raw_modes, list) and raw_modes):
        force = (
            force_override
            if force_override is not None
            else parse_numeric(data.get("unconstrained_muon_force_eV_per_A"))
        )
        stored_tol = parse_numeric(data.get("geom_force_tol_eV_per_A"))
        tol = (
            tol_override
            if tol_override is not None
            else (
                float(stored_tol)
                if stored_tol is not None and math.isfinite(stored_tol) and stored_tol > 0.0
                else DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
            )
        )
        if force is not None and math.isfinite(force) and force > tol:
            return (
                rejected,
                "Transition-state ZPE was excluded because its unconstrained muon force "
                f"|F_μ| = {force:.4f} eV/Å exceeds {tol:g} eV/Å.",
            )

    return resolved, None


def _is_neb_peak_verdict(verdict: HessianSaddleVerdict | None) -> bool:
    return verdict is not None and verdict.kind is HessianVerdictKind.CONVERGED_NEB_PEAK


def _compose_quantum_barrier(
    *,
    source_kind: Literal["direct_saddle", "neb_peak"],
    classical_forward_eV: float | None,
    classical_reverse_eV: float | None,
    endpoint_delta_eV: float | None,
    reactant_zpe: _ResolvedZpe,
    product_zpe: _ResolvedZpe,
    saddle_zpe: _ResolvedZpe | None,
    saddle_geometry_fingerprint: str | None,
    saddle_verdict: HessianSaddleVerdict | None,
    uses_unrelaxed_saddle_zpe: bool,
    extra_notes: Sequence[str] = (),
) -> BarrierEvaluation:
    notes: list[str] = list(extra_notes)
    for role_label, resolved in (
        ("Initial-site", reactant_zpe),
        ("Final-site", product_zpe),
    ):
        stale = _stale_zpe_note(role_label, resolved)
        if stale:
            notes.append(stale)
    if saddle_zpe is not None:
        stale_saddle = _stale_zpe_note("Transition-state", saddle_zpe)
        if stale_saddle:
            notes.append(stale_saddle)

    s_zpe = saddle_zpe.zpe_eV if saddle_zpe is not None else None
    s_scope = saddle_zpe.scope if saddle_zpe is not None and s_zpe is not None else None
    r_zpe = reactant_zpe.zpe_eV
    r_scope = reactant_zpe.scope if r_zpe is not None else None
    p_zpe = product_zpe.zpe_eV
    p_scope = product_zpe.scope if p_zpe is not None else None
    effective_unrelaxed_saddle_zpe = bool(uses_unrelaxed_saddle_zpe and s_zpe is not None)

    quantum_forward: float | None = None
    quantum_reverse: float | None = None
    zpe_exceeds_forward = False
    zpe_exceeds_reverse = False
    if classical_forward_eV is not None and s_zpe is not None and r_zpe is not None:
        quantum_forward = float(classical_forward_eV) + float(s_zpe) - float(r_zpe)
        if quantum_forward < 0.0:
            zpe_exceeds_forward = True
            notes.append(
                "Zero-point energy difference exceeds the classical forward barrier "
                "(ΔE_eff < 0 eV); the signed value is preserved without clamping."
            )
    if classical_reverse_eV is not None and s_zpe is not None and p_zpe is not None:
        quantum_reverse = float(classical_reverse_eV) + float(s_zpe) - float(p_zpe)
        if quantum_reverse < 0.0:
            zpe_exceeds_reverse = True
            notes.append(
                "Zero-point energy difference exceeds the classical reverse barrier "
                "(ΔE_eff < 0 eV); the signed value is preserved without clamping."
            )

    active_scopes: set[PhononScopeName] = set()
    if quantum_forward is not None:
        if r_scope is not None:
            active_scopes.add(r_scope)
        if s_scope is not None:
            active_scopes.add(s_scope)
    if quantum_reverse is not None:
        if p_scope is not None:
            active_scopes.add(p_scope)
        if s_scope is not None:
            active_scopes.add(s_scope)
    mixed_scopes = (
        PHONON_SCOPE_FULL_CELL in active_scopes and PHONON_SCOPE_MUON_ONLY in active_scopes
    )
    if mixed_scopes:
        notes.append(
            "Mixed ZPE scope: combines Full cell and Muon only phonon calculations; "
            "use matching phonon scopes for publication-grade barriers."
        )
    elif active_scopes == {PHONON_SCOPE_MUON_ONLY}:
        notes.append(
            "ZPE values use frozen-host Muon only phonons (host lattice coupling neglected)."
        )
    if effective_unrelaxed_saddle_zpe and (
        quantum_forward is not None or quantum_reverse is not None
    ):
        notes.append(
            "Transition-state ZPE comes from an unrelaxed pre-screen geometry; "
            "confirm with a relaxed transition-state Hessian."
        )
    elif (
        s_zpe is not None
        and _is_neb_peak_verdict(saddle_verdict)
        and (quantum_forward is not None or quantum_reverse is not None)
    ):
        notes.append("Transition-state ZPE comes from a Hessian at the converged NEB peak.")

    return BarrierEvaluation(
        source_kind=source_kind,
        comparable=True,
        classical_forward_eV=classical_forward_eV,
        classical_reverse_eV=classical_reverse_eV,
        endpoint_delta_eV=endpoint_delta_eV,
        quantum_forward_eV=quantum_forward,
        quantum_reverse_eV=quantum_reverse,
        reactant_zpe_eV=r_zpe,
        product_zpe_eV=p_zpe,
        saddle_zpe_eV=s_zpe,
        reactant_zpe_scope=r_scope,
        product_zpe_scope=p_scope,
        saddle_zpe_scope=s_scope,
        saddle_geometry_fingerprint=saddle_geometry_fingerprint,
        saddle_verdict=saddle_verdict,
        mixed_zpe_scopes=mixed_scopes,
        uses_unrelaxed_saddle_zpe=effective_unrelaxed_saddle_zpe,
        zpe_exceeds_classical_forward=zpe_exceeds_forward,
        zpe_exceeds_classical_reverse=zpe_exceeds_reverse,
        incomparability_reasons=(),
        provenance_notes=tuple(dict.fromkeys(notes)),
    )


def energy_barrier_neb_path_source_for_result(
    document: ProjectDocument,
    neb_result: Result | None,
) -> Mapping[str, object] | None:
    """Return the path source snapshot bound to ``neb_result``'s NEB job, if any."""

    if neb_result is None:
        return None
    run = run_for_result(document, neb_result)
    job_id = run.job_id if run is not None else None
    if job_id is None:
        return None
    definitions = [
        definition
        for definition in document.calculations.values()
        if definition.workflow_stage == WorkflowStage.ENERGY_BARRIERS
        and definition.calc_type
        in (NUDGED_ELASTIC_BAND_SET_CALC_TYPE, TRANSITION_STATE_SEARCH_SET_CALC_TYPE)
    ]
    # Prefer the source snapshot stored directly on the definition that submitted the job.
    for definition in definitions:
        mapping = definition.parameters.get("job_ids_by_label")
        if not isinstance(mapping, Mapping):
            continue
        matched_keys = {
            str(key).strip()
            for key, raw_job_id in mapping.items()
            if uuid_or_none(raw_job_id) == job_id
        }
        if not matched_keys:
            continue
        config = definition.parameters.get("configuration")
        raw_sources = config.get("sources") if isinstance(config, Mapping) else None
        if isinstance(raw_sources, list):
            for entry in raw_sources:
                if isinstance(entry, Mapping) and str(entry.get("key", "")).strip() in matched_keys:
                    return entry
    return energy_barrier_neb_sources_by_job_id(document, definitions).get(job_id)


def _neb_endpoint_revision_matches(
    *,
    side: Literal["reactant", "product"],
    role_label: str,
    candidate: QuantumSourceCandidate,
    neb_result: Result | None,
    neb_source: Mapping[str, object] | None,
    band_image: TransitionStateImage | None,
    host: Structure | None = None,
    charge_state: str | None,
) -> tuple[bool, str]:
    """Check whether ``candidate``'s relaxation revision matches the endpoint used by the NEB band."""

    data = (
        neb_result.data if neb_result is not None and isinstance(neb_result.data, Mapping) else {}
    )
    src = neb_source if isinstance(neb_source, Mapping) else {}
    cand_run_id = str(candidate.run.id)
    cand_struct_id = str(candidate.structure.id)
    cand_fp = structure_geometry_fingerprint(candidate.structure)

    recorded_runs = [
        str(val).strip()
        for val in (data.get(f"{side}_run_id"), src.get(f"{side}_run_id"))
        if isinstance(val, str) and val.strip()
    ]
    recorded_structs = [
        str(val).strip()
        for val in (data.get(f"{side}_structure_id"), src.get(f"{side}_structure_id"))
        if isinstance(val, str) and val.strip()
    ]
    recorded_fps = [
        str(val).strip()
        for val in (
            data.get(f"{side}_geometry_fingerprint"),
            src.get(f"{side}_geometry_fingerprint"),
        )
        if isinstance(val, str) and val.strip()
    ]

    # Identity check: matching structure ID alone never proves revision identity
    # (continued relaxations update coordinates in place under the same structure ID),
    # whereas a differing structure ID immediately invalidates the endpoint.
    if any(struct_id != cand_struct_id for struct_id in recorded_structs):
        return (
            False,
            f"{role_label} ZPE was excluded from the NEB barrier because the endpoint "
            "structure changed since the NEB band ran.",
        )

    if recorded_runs or recorded_fps:
        if any(run_id != cand_run_id for run_id in recorded_runs):
            return (
                False,
                f"{role_label} ZPE was excluded from the NEB barrier because the endpoint was "
                "re-relaxed since the NEB band ran.",
            )
        if any(fp != cand_fp for fp in recorded_fps):
            return (
                False,
                f"{role_label} ZPE was excluded from the NEB barrier because the endpoint "
                "geometry changed since the NEB band ran.",
            )
        return True, ""

    if band_image is not None:
        try:
            band_struct = structure_from_transition_state_image(
                band_image,
                parent_structure_id=candidate.structure.parent_structure_id,
            )
            if _structures_match_in_host_frame(
                host, candidate.structure, band_struct, charge_state=charge_state
            ):
                return True, ""
        except ValueError:
            pass
        return (
            False,
            f"{role_label} ZPE was excluded from the NEB barrier because the band endpoint "
            "geometry does not match the current endpoint relaxation.",
        )

    return (
        False,
        f"{role_label} ZPE was excluded from the NEB barrier because the band does not record "
        "which endpoint relaxation revision it used.",
    )


def evaluate_path_barriers(
    document: ProjectDocument,
    *,
    reactant: QuantumSourceCandidate,
    product: QuantumSourceCandidate,
    saddle: PhononSourceCandidate | None = None,
    neb_result: Result | None = None,
    neb_images: Sequence[TransitionStateImage] | None = None,
    output_directory: Callable[[Job], Path | None] | None = None,
    allow_unrelaxed_saddle_zpe: bool = True,
    input_owners: JobInputOwners | None = None,
) -> PathBarrierSummary:
    """Evaluate comparable classical and Ito et al. quantum-corrected barriers for a path.

    Implements ``ΔE_eff = ΔE_cl + ZPE_TS - ZPE_IS`` (Ito et al., Phys. Rev. B 108,
    224301 (2023)) while enforcing:

    - Full :func:`relaxation_calculation_key` comparability (host, charge,
      supercell matrix, XC, spin, cut-off/basis, k-point grid) before
      subtracting energies;
    - Strict geometry-fingerprint / relaxation-run binding for every ZPE so
      unrelaxed pre-screens or earlier relaxations never contaminate newer
      geometries;
    - Separation of direct-saddle barriers and NEB-peak barriers whenever their
      geometries differ;
    - Signed negative ``ΔE_eff`` preservation without clamping to zero;
    - Explicit provenance notes for mixed ``Full cell`` + ``Muon only`` ZPE
      pairings or unrelaxed pre-screens.
    """

    if input_owners is None and output_directory is not None:
        input_owners = JobInputOwners(document, output_directory)
    endpoint_comp = compare_relaxation_comparability(
        document,
        (reactant, product),
        output_directory=output_directory,
        input_owners=input_owners,
    )
    newest_phonons = newest_phonon_results(document)
    raw_reactant_zpe = _resolve_candidate_zpe(document, newest_phonons, reactant)
    raw_product_zpe = _resolve_candidate_zpe(document, newest_phonons, product)
    raw_saddle_zpe = (
        _resolve_candidate_zpe(document, newest_phonons, saddle) if saddle is not None else None
    )

    r_held = relaxation_held_muon_by_symmetry(document, reactant)
    p_held = relaxation_held_muon_by_symmetry(document, product)
    s_held = relaxation_held_muon_by_symmetry(document, saddle)
    r_force, r_tol = _relaxation_force_fallback(
        document,
        reactant,
        raw_reactant_zpe.result.data
        if raw_reactant_zpe.result is not None and isinstance(raw_reactant_zpe.result.data, Mapping)
        else {},
    )
    p_force, p_tol = _relaxation_force_fallback(
        document,
        product,
        raw_product_zpe.result.data
        if raw_product_zpe.result is not None and isinstance(raw_product_zpe.result.data, Mapping)
        else {},
    )
    reactant_zpe, reactant_zpe_note = _validate_endpoint_zpe(
        "Initial-site",
        raw_reactant_zpe,
        force_override=r_force,
        tol_override=r_tol,
        held_by_symmetry=r_held,
    )
    product_zpe, product_zpe_note = _validate_endpoint_zpe(
        "Final-site",
        raw_product_zpe,
        force_override=p_force,
        tol_override=p_tol,
        held_by_symmetry=p_held,
    )

    saddle_fp = phonon_source_geometry_fingerprint(saddle) if saddle is not None else None
    s_force: float | None = None
    s_tol: float | None = None
    saddle_verdict: HessianSaddleVerdict | None = None
    if (
        saddle is not None
        and raw_saddle_zpe is not None
        and raw_saddle_zpe.result is not None
        and isinstance(raw_saddle_zpe.result.data, Mapping)
        and raw_saddle_zpe.source_state is PhononZpeSource.CURRENT
    ):
        s_force, s_tol = _relaxation_force_fallback(document, saddle, raw_saddle_zpe.result.data)
        saddle_verdict = evaluate_hessian_saddle_verdict(
            raw_saddle_zpe.result.data,
            is_unrelaxed=isinstance(saddle, UnrelaxedTransitionStateSource)
            or raw_saddle_zpe.result_is_unrelaxed,
            unconstrained_muon_force_eV_per_A=s_force,
            force_tolerance_eV_per_A=s_tol,
        )
    saddle_zpe, saddle_zpe_note = _validate_saddle_zpe(
        raw_saddle_zpe,
        saddle_verdict,
        force_override=s_force,
        tol_override=s_tol,
        held_by_symmetry=s_held,
    )

    direct_eval: BarrierEvaluation | None = None
    if saddle is not None:
        if isinstance(saddle, UnrelaxedTransitionStateSource):
            saddle_charge = phonon_source_charge_state(saddle)
            endpoint_charge = charge_state_for_job(reactant.job)
            charge_mismatch = saddle_charge != endpoint_charge
            direct_notes: list[str] = []
            for note in (reactant_zpe_note, product_zpe_note):
                if note:
                    direct_notes.append(note)
            direct_reasons = [
                "Transition state has not been structurally relaxed; direct-saddle "
                "classical barrier energy is unavailable."
            ]
            direct_s_zpe: float | None = None
            direct_s_scope: PhononScopeName | None = None
            if charge_mismatch:
                direct_reasons.append(
                    "Muon charge states differ between the endpoints and the transition state."
                )
            elif not allow_unrelaxed_saddle_zpe:
                if raw_saddle_zpe is not None and raw_saddle_zpe.zpe_eV is not None:
                    direct_notes.append(
                        "Unrelaxed transition-state ZPE was excluded by caller option."
                    )
            else:
                if saddle_zpe_note:
                    direct_notes.append(saddle_zpe_note)
                elif saddle_zpe is not None and saddle_zpe.zpe_eV is not None:
                    direct_s_zpe = saddle_zpe.zpe_eV
                    direct_s_scope = saddle_zpe.scope
                    zpe_source = (
                        "Converged NEB peak"
                        if _is_neb_peak_verdict(saddle_verdict)
                        else "Unrelaxed transition-state pre-screen"
                    )
                    direct_notes.append(
                        f"{zpe_source} ZPE is available, but a direct "
                        "classical barrier requires relaxing the transition state."
                    )
            direct_eval = BarrierEvaluation(
                source_kind="direct_saddle",
                comparable=False,
                reactant_zpe_eV=reactant_zpe.zpe_eV,
                product_zpe_eV=product_zpe.zpe_eV,
                saddle_zpe_eV=direct_s_zpe,
                reactant_zpe_scope=reactant_zpe.scope if reactant_zpe.zpe_eV is not None else None,
                product_zpe_scope=product_zpe.scope if product_zpe.zpe_eV is not None else None,
                saddle_zpe_scope=direct_s_scope,
                saddle_geometry_fingerprint=saddle_fp,
                saddle_verdict=None if charge_mismatch else saddle_verdict,
                uses_unrelaxed_saddle_zpe=direct_s_zpe is not None
                and not _is_neb_peak_verdict(saddle_verdict),
                incomparability_reasons=tuple(direct_reasons),
                provenance_notes=tuple(dict.fromkeys(direct_notes)),
            )
        else:
            saddle_comp = compare_relaxation_comparability(
                document,
                (reactant, product, saddle),
                output_directory=output_directory,
                input_owners=input_owners,
            )
            missing_energy_reasons: list[str] = []
            if reactant.total_energy_eV is None or not math.isfinite(
                float(reactant.total_energy_eV)
            ):
                missing_energy_reasons.append("Initial endpoint is missing a finite total energy.")
            if product.total_energy_eV is None or not math.isfinite(float(product.total_energy_eV)):
                missing_energy_reasons.append("Final endpoint is missing a finite total energy.")
            if saddle.total_energy_eV is None or not math.isfinite(float(saddle.total_energy_eV)):
                missing_energy_reasons.append("Transition state is missing a finite total energy.")
            if not saddle_comp.comparable or missing_energy_reasons:
                direct_eval = BarrierEvaluation(
                    source_kind="direct_saddle",
                    comparable=False,
                    saddle_geometry_fingerprint=saddle_fp,
                    saddle_verdict=saddle_verdict,
                    incomparability_reasons=(*saddle_comp.reasons, *missing_energy_reasons),
                )
            else:
                e_is = float(reactant.total_energy_eV)  # type: ignore[arg-type]
                e_fs = float(product.total_energy_eV)  # type: ignore[arg-type]
                e_ts = float(saddle.total_energy_eV)  # type: ignore[arg-type]
                direct_extra = [
                    note for note in (reactant_zpe_note, product_zpe_note, saddle_zpe_note) if note
                ]
                direct_eval = _compose_quantum_barrier(
                    source_kind="direct_saddle",
                    classical_forward_eV=e_ts - e_is,
                    classical_reverse_eV=e_ts - e_fs,
                    endpoint_delta_eV=e_fs - e_is,
                    reactant_zpe=reactant_zpe,
                    product_zpe=product_zpe,
                    saddle_zpe=saddle_zpe,
                    saddle_geometry_fingerprint=saddle_fp,
                    saddle_verdict=saddle_verdict,
                    uses_unrelaxed_saddle_zpe=False,
                    extra_notes=direct_extra,
                )

    neb_eval: BarrierEvaluation | None = None
    neb_peak_fp: str | None = None
    peak_structure: Structure | None = None
    geometries_differ = False
    if neb_result is not None or neb_images is not None:
        neb_forward: float | None = None
        neb_reverse: float | None = None
        neb_delta: float | None = None
        if neb_images is not None and len(neb_images) >= 2:
            image_energies = [float(img.energy) for img in neb_images]
            if all(math.isfinite(val) for val in image_energies):
                peak_energy = max(image_energies)
                neb_forward = peak_energy - image_energies[0]
                neb_reverse = peak_energy - image_energies[-1]
                neb_delta = image_energies[-1] - image_energies[0]
            try:
                _peak_idx, peak_image = strict_interior_neb_peak(neb_images)
                peak_structure = structure_from_transition_state_image(
                    peak_image,
                    parent_structure_id=reactant.structure.parent_structure_id,
                )
                neb_peak_fp = structure_geometry_fingerprint(peak_structure)
            except ValueError:
                peak_structure = None
                neb_peak_fp = None
        elif neb_result is not None and isinstance(neb_result.data, Mapping):
            neb_forward, neb_reverse, neb_delta = neb_barrier_energies(neb_result.data)

        if not endpoint_comp.comparable:
            neb_eval = BarrierEvaluation(
                source_kind="neb_peak",
                comparable=False,
                saddle_geometry_fingerprint=neb_peak_fp,
                incomparability_reasons=endpoint_comp.reasons,
            )
        else:
            neb_notes: list[str] = []
            applicable_saddle_zpe: _ResolvedZpe | None = None
            applicable_verdict: HessianSaddleVerdict | None = None
            neb_uses_unrelaxed = False
            endpoint_charge = charge_state_for_job(reactant.job)
            host_id = (
                reactant.structure.parent_structure_id
                or reactant.site.source_structure_id
                or document.project.host_structure_id
            )
            host = document.structures.get(host_id) if host_id is not None else None
            if saddle is not None:
                saddle_charge = phonon_source_charge_state(saddle)
                if saddle_charge != endpoint_charge:
                    neb_notes.append(
                        "Linked transition state has a different muon charge state from the NEB "
                        "endpoints; its ZPE and Hessian verdict were not applied to the NEB peak."
                    )
                elif peak_structure is None or neb_peak_fp is None:
                    neb_notes.append(
                        "NEB peak geometry is unavailable to verify a match with the linked "
                        "transition state; direct-saddle ZPE was not applied to the NEB barrier."
                    )
                elif not _structures_match_in_host_frame(
                    host, saddle.structure, peak_structure, charge_state=endpoint_charge
                ):
                    geometries_differ = True
                    neb_notes.append(
                        "Direct-saddle ZPE was not applied to the NEB peak because their "
                        "geometries differ; see the direct-saddle barrier separately."
                    )
                else:
                    is_unrelaxed_saddle = isinstance(saddle, UnrelaxedTransitionStateSource)
                    if is_unrelaxed_saddle and not allow_unrelaxed_saddle_zpe:
                        neb_notes.append(
                            "Unrelaxed transition-state ZPE was excluded by caller option."
                        )
                    else:
                        applicable_saddle_zpe = saddle_zpe
                        applicable_verdict = saddle_verdict
                        neb_uses_unrelaxed = is_unrelaxed_saddle and not _is_neb_peak_verdict(
                            saddle_verdict
                        )
                        if saddle_zpe_note:
                            neb_notes.append(saddle_zpe_note)

            neb_source = energy_barrier_neb_path_source_for_result(document, neb_result)
            reactant_ok, reactant_note = _neb_endpoint_revision_matches(
                side="reactant",
                role_label="Initial-site",
                candidate=reactant,
                neb_result=neb_result,
                neb_source=neb_source,
                band_image=neb_images[0]
                if neb_images is not None and len(neb_images) >= 2
                else None,
                host=host,
                charge_state=endpoint_charge,
            )
            product_ok, product_note = _neb_endpoint_revision_matches(
                side="product",
                role_label="Final-site",
                candidate=product,
                neb_result=neb_result,
                neb_source=neb_source,
                band_image=neb_images[-1]
                if neb_images is not None and len(neb_images) >= 2
                else None,
                host=host,
                charge_state=endpoint_charge,
            )
            empty_zpe = _ResolvedZpe(None, None, None, None, False)
            neb_reactant_zpe = reactant_zpe if reactant_ok else empty_zpe
            neb_product_zpe = product_zpe if product_ok else empty_zpe
            if reactant_ok and reactant_zpe_note:
                neb_notes.append(reactant_zpe_note)
            elif not reactant_ok and reactant_note and raw_reactant_zpe.zpe_eV is not None:
                neb_notes.append(reactant_note)
            if product_ok and product_zpe_note:
                neb_notes.append(product_zpe_note)
            elif not product_ok and product_note and raw_product_zpe.zpe_eV is not None:
                neb_notes.append(product_note)

            neb_eval = _compose_quantum_barrier(
                source_kind="neb_peak",
                classical_forward_eV=neb_forward,
                classical_reverse_eV=neb_reverse,
                endpoint_delta_eV=neb_delta,
                reactant_zpe=neb_reactant_zpe,
                product_zpe=neb_product_zpe,
                saddle_zpe=applicable_saddle_zpe,
                saddle_geometry_fingerprint=neb_peak_fp,
                saddle_verdict=applicable_verdict,
                uses_unrelaxed_saddle_zpe=neb_uses_unrelaxed,
                extra_notes=neb_notes,
            )

    return PathBarrierSummary(
        reactant_key=reactant.key,
        product_key=product.key,
        saddle_key=saddle.key if saddle is not None else None,
        endpoints_comparable=endpoint_comp.comparable,
        incomparability_reasons=endpoint_comp.reasons,
        direct_saddle=direct_eval,
        neb_peak=neb_eval,
        geometries_differ=geometries_differ,
    )


def completed_muon_relaxation_sources(
    document: ProjectDocument | None,
    rows: Iterable[MuonRelaxationRowJob],
    *,
    run_for_job: Callable[[UUID], CalculationRun | None],
    total_energy_for_job: Callable[[UUID], float | None],
    include_transition_states: bool = False,
) -> list[CompletedRelaxationAnalysisSource]:
    """Return the converged, completed muon relaxations as analysis sources.

    ``rows`` are the host's muon-relaxation rows with their bound jobs. A row
    contributes once per job when the job completed, its run converged and has
    a result with a derived structure, and a folded host muon position is known:
    from the result payload, else from the relaxed supercell mapped to the host
    cell with the row's stored supercell matrix
    (:func:`host_muon_position_from_relaxed_structure`). Transition-state sites
    are excluded by default so they never enter equilibrium relaxation clustering.
    Each source carries its calculation key (:func:`relaxation_calculation_key`).
    Sources are sorted by total energy (unknown last), then case-insensitive label.
    """

    if document is None:
        return []
    sources: list[CompletedRelaxationAnalysisSource] = []
    seen = {job_id for ids in conflicting_relaxation_outputs(document).values() for job_id in ids}
    rows_by_job = muon_relaxation_rows_by_job(document)
    site_by_run_id = {
        site.relaxation_run_id: site
        for site in document.sites.values()
        if site.relaxation_run_id is not None
    }
    for label, charge_state, site_id, job in rows:
        if job is None or job.status != JobStatus.COMPLETED or job.id in seen:
            continue
        run = run_for_job(job.id)
        if run is None or run.result_id is None or run.convergence_achieved is False:
            continue
        entry = rows_by_job.get(job.id)
        if not include_transition_states:
            if isinstance(entry, Mapping) and str(entry.get("superseded_site_id") or "").strip():
                continue
            site = (
                document.sites.get(site_id) if site_id is not None else site_by_run_id.get(run.id)
            )
            resolved_charge = charge_state_for_job(job) or canonical_charge_state(charge_state)
            if site is not None and is_transition_state_for_charge(site, resolved_charge):
                continue
        result = document.results.get(run.result_id)
        if result is None or not result.derived_structure_ids:
            continue
        structure_id = result.derived_structure_ids[0]
        structure = document.structures.get(structure_id)
        if structure is None:
            continue
        fractional = None
        if isinstance(result.data, dict):
            fractional = coerce_fractional_triplet(
                result.data.get("muon_final_fractional_position_host_frame")
            )
            if fractional is None:
                fractional = coerce_fractional_triplet(
                    result.data.get("muon_final_fractional_position_host")
                )
        if fractional is None:
            fractional = host_muon_position_from_relaxed_structure(structure, entry)
        if fractional is None:
            continue
        sources.append(
            CompletedRelaxationAnalysisSource(
                job_id=job.id,
                job_label=label,
                charge_state=charge_state,
                structure_id=structure_id,
                site_id=site_id,
                folded_fractional_position=fractional,
                total_energy_ev=total_energy_for_job(job.id),
                calculation=relaxation_calculation_key(entry, structure),
            )
        )
        seen.add(job.id)
    return sorted(
        sources,
        key=lambda source: (
            float("inf") if source.total_energy_ev is None else float(source.total_energy_ev),
            source.job_label.casefold(),
        ),
    )


def pristine_displacement_reference_options(
    document: ProjectDocument | None,
    completed_jobs: Iterable[CompletedPristineJob],
) -> list[tuple[UUID, str, bool]]:
    """Return displacement-analysis reference options as ``(structure_id, label, blocked)``.

    Starts with the active host structure (usable), followed by each job in
    ``completed_jobs`` (usable unless ``job.fix_all_cell is False``, in which
    case it is marked blocked with ``"(free cell; unavailable)"``).
    """

    if document is None:
        return []

    options: list[tuple[UUID, str, bool]] = []
    host = active_host_structure(document)
    if host is not None:
        options.append((host.id, f"Host structure - {host.label}", False))

    for job in completed_jobs:
        fixed_cell = job.fix_all_cell is not False
        label = f"Pristine relaxed - {job.job_label}"
        if not fixed_cell:
            label = f"{label} (free cell; unavailable)"
        options.append((job.structure_id, label, not fixed_cell))
    return options


def default_displacement_reference_id(
    document: ProjectDocument | None,
    completed_jobs: Iterable[CompletedPristineJob],
    comparison_options: Iterable[tuple[UUID, str, bool]],
) -> UUID | None:
    """Return the newest usable completed pristine-relaxation structure id, else ``None`` (the host)."""

    usable = {structure_id for structure_id, _label, blocked in comparison_options if not blocked}
    return newest_completed_structure_id(
        document,
        [job for job in completed_jobs if job.structure_id in usable],
    )


def newest_completed_structure_id(
    document: ProjectDocument | None, jobs: Iterable[CompletedPristineJob]
) -> UUID | None:
    """Return the relaxed structure of the most recently completed job in ``jobs``."""

    if document is None:
        return None
    newest: tuple[datetime, UUID] | None = None
    for job in jobs:
        record = document.jobs.get(job.job_id)
        if record is None or record.completed_at is None:
            continue
        completed_at = as_aware_utc(record.completed_at)
        if newest is None or completed_at > as_aware_utc(newest[0]):
            newest = (completed_at, job.structure_id)
    return newest[1] if newest is not None else None


def relaxation_sources_for_labels(
    sources: Iterable[CompletedRelaxationAnalysisSource],
    labels: Iterable[str],
) -> list[CompletedRelaxationAnalysisSource]:
    """Select sources by ``"{charge prefix}:{label}"`` key or by bare job label."""

    wanted = {str(label) for label in labels}
    selected: list[CompletedRelaxationAnalysisSource] = []
    for source in sources:
        key = charge_qualified_row_key(source.charge_state, source.job_label)
        if key in wanted or source.job_label in wanted:
            selected.append(source)
    return selected


def completed_pristine_relaxation_jobs(
    document: ProjectDocument | None,
    rows: Iterable[PristineRelaxationRowLike],
    states: Mapping[str, RelaxationRowStateLike],
    *,
    run_for_job: Callable[[UUID], CalculationRun | None],
    host_structure_id: UUID | None = None,
) -> list[CompletedPristineJob]:
    """Return the completed pristine relaxations that produced a relaxed structure.

    ``rows`` are the active pristine-relaxation definition's rows and ``states``
    its live row states keyed by row label. Rows are returned in label order.
    """

    if document is None:
        return []
    resolved_host_id = host_structure_id
    if resolved_host_id is None:
        host = active_host_structure(document)
        resolved_host_id = host.id if host is not None else None
    row_list = list(rows)
    parameter_values_by_label = {row.label: dict(row.parameter_values) for row in row_list}
    supercell_label_by_row = {
        row.label: supercell_display_label(
            document,
            host_structure_id=resolved_host_id,
            matrix=row.supercell_matrix,
        )
        for row in row_list
    }
    fix_all_cell_by_row = {row.label: bool(row.fix_all_cell) for row in row_list}

    completed: list[CompletedPristineJob] = []
    for row_label, state in sorted(states.items()):
        if state.status != JobStatus.COMPLETED.value:
            continue
        if state.job_id is None:
            continue
        run = run_for_job(state.job_id)
        if run is None or run.result_id is None:
            continue
        result = document.results.get(run.result_id)
        if result is None or not result.derived_structure_ids:
            continue
        completed.append(
            CompletedPristineJob(
                job_id=state.job_id,
                job_label=row_label,
                structure_id=result.derived_structure_ids[0],
                supercell_label=supercell_label_by_row.get(row_label, "Unit cell"),
                status=state.status,
                total_energy=state.total_energy,
                lattice_a=state.lattice_a,
                lattice_b=state.lattice_b,
                lattice_c=state.lattice_c,
                parameter_values=parameter_values_by_label.get(row_label, {}),
                fix_all_cell=fix_all_cell_by_row.get(row_label),
                host_lattice_lengths=getattr(state, "host_lattice_lengths", None),
            )
        )
    return completed


__all__ = [
    "BarrierEvaluation",
    "PHONON_JOB_MAPPING",
    "PHONON_SOURCE_FINGERPRINT_MAPPING",
    "PHONON_SOURCE_RUN_MAPPING",
    "PathBarrierSummary",
    "PhononSourceCandidate",
    "PhononZpeSource",
    "RESULT_ROW_PREFIX",
    "RelaxationComparability",
    "SELECTED_SOURCES_KEY",
    "CompletedPristineJob",
    "CompletedRelaxationAnalysisSource",
    "CorrectedEnergies",
    "ENERGY_BARRIERS_FORM_STATE_KEY",
    "EnergyBarrierCompletedNebCandidate",
    "EnergyBarrierNebCandidate",
    "EnergyBarrierSourceCandidate",
    "MuonRelaxationRowJob",
    "RELAXATION_ENERGY_PARAMETERS",
    "PristineRelaxationRowLike",
    "QuantumSourceCandidate",
    "RelaxationRowStateLike",
    "SITE_KEY_CHARGE_STATE_PROPERTY",
    "UnrelaxedTransitionStateSource",
    "charge_state_for_job",
    "job_charge_states",
    "charge_state_label_for_job",
    "coerce_fractional_triplet",
    "compare_relaxation_comparability",
    "completed_energy_barrier_neb_candidates",
    "completed_muon_relaxation_sources",
    "completed_pristine_relaxation_jobs",
    "conflicted_relaxation_jobs_by_site_charge",
    "default_displacement_reference_id",
    "eligible_energy_barrier_endpoint_candidates",
    "eligible_energy_barrier_source_candidates",
    "eligible_phonon_source_candidates",
    "eligible_quantum_source_candidates",
    "energy_barrier_form_state",
    "energy_barrier_generated_sources",
    "energy_barrier_max_path_length_text",
    "energy_barrier_neb_result_path_label",
    "energy_barrier_neb_source_candidates",
    "energy_barrier_neb_sources_by_job_id",
    "energy_barrier_path_preview_structure",
    "energy_barrier_hop_copies",
    "energy_barrier_hop_symmetry",
    "energy_barrier_magnetic_counterparts",
    "energy_barrier_source_label",
    "energy_barrier_source_stale_reason",
    "enumerate_energy_barrier_source_candidates",
    "evaluate_path_barriers",
    "evaluate_transition_state_hessian",
    "TransitionStateHessianAssessment",
    "find_phonon_job_for_source_key",
    "float_from_source",
    "host_muon_position_from_relaxed_structure",
    "fractional_triplet_from_source",
    "keep_stored_path_keys",
    "INVALID_HOP_REASON",
    "INVALID_HOP_REASON_PREFIX",
    "invalid_hop_explanation",
    "invalid_hop_reason",
    "is_add_hops_reason",
    "energy_barrier_stored_hops",
    "judge_stored_hops",
    "remove_stored_hops",
    "mark_invalid_hops",
    "LEGACY_ADD_HOPS_REASON_PREFIXES",
    "StoredHopJudgement",
    "stored_hop_charge_state",
    "energy_barrier_mutable_source_lists",
    "RegeneratedHops",
    "mixes_calculations",
    "muon_relaxation_rows_by_job",
    "newest_completed_structure_id",
    "newest_phonon_results",
    "observed_input_files",
    "observed_input_settings",
    "newest_results_for_calc_type",
    "orphan_result_charge_label",
    "orphan_result_site_label",
    "phonon_job_for_row",
    "phonon_result_source_state",
    "phonon_source_candidate_by_key",
    "phonon_source_charge_state",
    "phonon_source_geometry_fingerprint",
    "phonon_source_is_transition_state",
    "phonon_zpe_source_state",
    "pristine_displacement_reference_options",
    "quantum_phonon_definitions",
    "quantum_seed_name_for_key",
    "quantum_source_base_label",
    "quantum_source_candidate_by_key",
    "quantum_source_corrected_relative_energies",
    "quantum_source_energy_group",
    "quantum_source_label",
    "quantum_source_labels_by_key",
    "quantum_source_key",
    "quantum_source_relative_energies",
    "relaxation_calculation_key",
    "relaxation_sources_for_labels",
    "result_row_key",
    "run_for_result",
    "selected_energy_barrier_endpoint_keys",
    "serialize_energy_barrier_neb_sources",
    "serialize_energy_barrier_source_candidates",
    "relaxed_site_job_keys",
    "relaxed_site_row_keys",
    "remove_selected_sources",
    "selected_source_keys",
    "serialize_quantum_sources",
    "site_charge_state_relaxation_jobs",
    "site_key_charge_state",
    "site_linked_charge_state",
    "site_source_key_for_charge",
    "source_relaxation_parameter_values",
    "CONVERGED_NEB_PEAK_META",
    "is_converged_neb_peak",
    "neb_peak_force_tolerance",
    "site_geometry_is_converged_neb_peak",
    "strict_interior_neb_peak",
    "structure_from_transition_state_image",
    "structure_geometry_fingerprint",
    "uuid_from_source",
]
