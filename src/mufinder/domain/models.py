"""Core dataclasses for persisted MuFinder entities."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID, uuid4

from mufinder._version import current_version
from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
)
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def as_aware_utc(stamp: datetime) -> datetime:
    """Treat a naive timestamp as UTC so it can be compared with aware ones."""
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)


@dataclass(slots=True)
class Structure:
    """Crystallographic structure model."""

    id: UUID = field(default_factory=uuid4)
    label: str = ""
    origin: str = "imported"
    lattice_vectors: list[list[float]] = field(default_factory=list)
    species: list[str] = field(default_factory=list)
    fractional_positions: list[list[float]] = field(default_factory=list)
    source_file: str | None = None
    parent_structure_id: UUID | None = None
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CalculationDefinition:
    """A reusable definition of a scientific calculation."""

    id: UUID = field(default_factory=uuid4)
    workflow_stage: WorkflowStage = WorkflowStage.MUON_RELAXATION
    calc_type: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    input_structure_ids: list[UUID] = field(default_factory=list)
    input_site_ids: list[UUID] = field(default_factory=list)
    custom_param_text: str | None = None
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class CalculationRun:
    """A concrete execution attempt for one calculation definition."""

    id: UUID = field(default_factory=uuid4)
    definition_id: UUID | None = None
    job_id: UUID | None = None
    run_index: int = 1
    status: JobStatus = JobStatus.DEFINED
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result_id: UUID | None = None
    warnings: list[str] = field(default_factory=list)
    convergence_achieved: bool | None = None


@dataclass(slots=True)
class Result:
    """Structured result payload produced by a completed run."""

    id: UUID = field(default_factory=uuid4)
    calculation_run_id: UUID | None = None
    result_type: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    output_files: list[str] = field(default_factory=list)
    derived_structure_ids: list[UUID] = field(default_factory=list)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class ComparisonTable:
    """Persisted structure-comparison table for pristine-relaxation analysis."""

    id: UUID = field(default_factory=uuid4)
    label: str = ""
    experimental_structure_id: UUID | None = None
    dft_structure_ids: list[UUID] = field(default_factory=list)
    dft_labels: list[str] = field(default_factory=list)
    result_data: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class MuonSite:
    """Muon stopping-site representation across workflow stages.

    ``initial_fractional_position`` / ``initial_cartesian_position`` hold the
    position the site was generated (or staged) at, in the host cell, and never
    change when the site is relaxed. ``relaxed_fractional_position`` holds the
    relaxed muon position folded into the host cell while the site is linked to
    a completed relaxation run (``relaxation_run_id``), and ``None`` otherwise.
    The run's result stays the record; the site field is a convenience copy kept
    in step with it. :meth:`current_fractional_position` answers "where is the
    muon now". A site relaxed in both charge states links to the relaxation of
    the charge state it was first relaxed in (recorded in ``properties``); the
    other one is found through its muon-relaxation row (see :mod:`mufinder.services.site_relaxations`).
    """

    id: UUID = field(default_factory=uuid4)
    label: str = ""
    status: str = "generated"
    initial_fractional_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    initial_cartesian_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    relaxed_fractional_position: list[float] | None = None
    generation_method: str | None = None
    source_generation_batch_id: UUID | None = None
    source_structure_id: UUID | None = None
    relaxation_run_id: UUID | None = None
    total_energy_eV: float | None = None
    host_displacement_max: float | None = None
    cluster_id: UUID | None = None
    symmetry_label: str | None = None
    properties: dict[str, Any] = field(default_factory=dict)

    def current_fractional_position(self) -> list[float]:
        """Return the relaxed host-cell position when known, else the initial one."""

        if self.relaxed_fractional_position is not None:
            return self.relaxed_fractional_position
        return self.initial_fractional_position

    def record_relaxation(
        self,
        run_id: UUID,
        *,
        total_energy_eV: float | None,
        fractional_position: Iterable[float] | None,
    ) -> None:
        """Mark the site relaxed by ``run_id`` with its host-cell final position."""

        self.status = "relaxed"
        self.relaxation_run_id = run_id
        self.total_energy_eV = total_energy_eV
        self.relaxed_fractional_position = (
            [float(value) for value in fractional_position]
            if fractional_position is not None
            else None
        )

    def clear_relaxation(self) -> None:
        """Unlink the site from its relaxation run and drop the values copied from it."""

        self.relaxation_run_id = None
        self.total_energy_eV = None
        self.relaxed_fractional_position = None
        if self.status == "relaxed":
            self.status = "staged"


@dataclass(slots=True)
class GenerationRunMove:
    """One ``Cluster Positions`` step applied to some of a generation run's starts.

    ``original_positions`` maps each moved site's id (as text) to its initial
    fractional position before the move, so the starts the run produced can
    always be recovered.
    """

    anchor_fractional: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    original_positions: dict[str, list[float]] = field(default_factory=dict)
    moved_at: datetime = field(default_factory=utc_now)


#: Name of each :attr:`GenerationRun.method`, as the ``Generate Sites`` method
#: picker shows it and the Journal writes it.
GENERATION_METHOD_LABELS: dict[str, str] = {
    "random": "Random generation",
    "near_element": "Attach muon to element",
    "manual": "Custom coordinates",
    "uep_clusters": "UEP sites",
}


@dataclass(slots=True)
class GenerationRun:
    """One ``Generate Sites`` request: its inputs, seed, symmetry and outcome.

    ``parameters`` holds every input the method read. ``seed`` is the random
    seed a random run used (``None`` for the deterministic methods).
    ``uses_symmetry`` says whether the method used the host's symmetry; the
    space group is the one spglib detected at ``symmetry_tolerance_ang``, and
    ``space_group_symbol`` is ``None`` when none was detected and the host was
    treated as P1. ``site_ids`` are the starts the run made, which
    :attr:`MuonSite.source_generation_batch_id` points back to; the run keeps
    them after a start is removed. ``moves`` records each ``Cluster
    Positions`` step with the starts' coordinates before it.
    """

    id: UUID = field(default_factory=uuid4)
    method: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    uses_symmetry: bool = False
    symmetry_tolerance_ang: float | None = None
    space_group_symbol: str | None = None
    space_group_number: int | None = None
    symmetry_operation_count: int | None = None
    site_ids: list[UUID] = field(default_factory=list)
    requested_count: int | None = None
    distinct_site_count: int | None = None
    min_muon_muon_ang: float | None = None
    attempts_used: int | None = None
    retries: int | None = None
    source_structure_id: UUID | None = None
    created_at: datetime = field(default_factory=utc_now)
    moves: list[GenerationRunMove] = field(default_factory=list)


@dataclass(slots=True)
class Job:
    """A submitted or planned execution unit."""

    id: UUID = field(default_factory=uuid4)
    label: str = ""
    workflow_stage: WorkflowStage = WorkflowStage.MUON_RELAXATION
    calc_type: str = ""
    status: JobStatus = JobStatus.DEFINED
    # What an ``ACTIVE`` job was last seen doing; ``None`` in every other state.
    activity: JobActivity | None = None
    execution_target: str = "local"
    # When the job was added to the project. Unlike ``submitted_at`` it never
    # changes, so it defines the job's stable position in the dashboard.
    created_at: datetime = field(default_factory=utc_now)
    submitted_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    remote_job_id: str | None = None
    remote_directory: str | None = None
    num_processes: int | None = None
    tags: list[str] = field(default_factory=list)
    error_message: str | None = None
    # Why an ``ENDED`` job did not finish (``UNKNOWN`` when no cause was
    # identified); ``None`` in every other state.
    end_reason: EndReason | None = None
    last_checked_at: datetime | None = None
    last_status_source: str | None = None
    last_status_message: str | None = None
    dismissed_at: datetime | None = None


def _created_after(existing: Iterable[datetime]) -> datetime:
    """Return the current time, or one microsecond after the latest of ``existing`` when the clock ties."""

    now = utc_now()
    latest = max(existing, default=None)
    if latest is not None and now <= latest:
        return latest + timedelta(microseconds=1)
    return now


def next_job_created_at(existing_jobs: Iterable[Job]) -> datetime:
    """Return a creation timestamp later than every job in ``existing_jobs``.

    Jobs created in a tight loop (a batch submission) can read the same clock
    value, especially on Windows where the system clock is coarse. Bumping past
    the latest existing timestamp keeps creation order strictly increasing, so
    sorting by ``created_at`` reproduces it exactly after a reload.
    """

    return _created_after(job.created_at for job in existing_jobs)


def next_definition_created_at(existing_definitions: Iterable[CalculationDefinition]) -> datetime:
    """Return a creation timestamp later than every definition in ``existing_definitions``.

    As for :func:`next_job_created_at`: definitions registered in a tight loop
    keep a strictly increasing ``created_at``, so the newest-first order of a
    workflow's definitions is their creation order, before and after a reload.
    """

    return _created_after(definition.created_at for definition in existing_definitions)


@dataclass(slots=True)
class RelaxationAnalysisWorkspace:
    """A durable relaxation-analysis workspace grouping completed muon relaxations.

    Scientific fields (identity, charge state, host structure, included
    relaxation jobs, clustering configuration/results, preserved custom site
    annotations across cleared groupings, tab position and creation time) live
    in ``entities/analysis_workspaces/<id>.json``; display-only view state
    (``show_shifted_positions``, ``viewer_state``, ``displacement_state``) stays
    in ``ui_state["relaxation_analysis_view_states"]``.
    """

    id: UUID = field(default_factory=uuid4)
    name: str = "Relaxation analysis"
    charge_state: str = POSITIVE_MUON_CHARGE_STATE
    host_structure_id: UUID | None = None
    job_ids: list[UUID] = field(default_factory=list)
    clustering: dict[str, Any] = field(default_factory=dict)
    position: int = 0
    created_at: datetime = field(default_factory=utc_now)
    preserved_site_annotations: list[dict[str, Any]] = field(default_factory=list)


#: ``StoppingSite.origin_kind`` of a site that is one cluster of an analysis's grouping.
STOPPING_SITE_CLUSTER_ORIGIN = "cluster"
#: ``StoppingSite.origin_kind`` of a relaxed site that no grouped analysis includes.
STOPPING_SITE_SINGLE_RELAXATION_ORIGIN = "single_relaxation"
#: ``StoppingSite.origin_kind`` of an unrelaxed UEP electrostatic-potential minimum.
STOPPING_SITE_UEP_ORIGIN = "uep"
#: ``StoppingSite.origin_kind`` of a transition-state (saddle-point) site record.
STOPPING_SITE_TRANSITION_STATE_ORIGIN = "transition_state"

#: ``MuonSite.properties`` key mapping canonical charge states to ``"stopping_site"`` or ``"transition_state"``.
SITE_KINDS_BY_CHARGE_PROPERTY = "site_kinds_by_charge"
#: Charge-qualified site kind for an equilibrium muon stopping site.
SITE_KIND_STOPPING_SITE = "stopping_site"
#: Charge-qualified site kind for a transition-state (saddle-point) muon site.
SITE_KIND_TRANSITION_STATE = "transition_state"
SiteKind = Literal["stopping_site", "transition_state"]
_CHARGE_KIND_ORDER = (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE)


def _normalized_site_kind(value: object) -> SiteKind | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned == SITE_KIND_TRANSITION_STATE:
        return SITE_KIND_TRANSITION_STATE
    if cleaned == SITE_KIND_STOPPING_SITE:
        return SITE_KIND_STOPPING_SITE
    return None


def site_kind_for_charge(site: MuonSite, charge_state: str | None) -> SiteKind:
    """Return whether ``site`` is a stopping site or a transition state in ``charge_state``.

    Reads the charge-qualified mapping ``site.properties["site_kinds_by_charge"]``;
    any charge state not listed defaults to :data:`SITE_KIND_STOPPING_SITE`.
    """

    canonical = canonical_charge_state(charge_state)
    if not canonical:
        return SITE_KIND_STOPPING_SITE
    raw = site.properties.get(SITE_KINDS_BY_CHARGE_PROPERTY)
    if not isinstance(raw, Mapping):
        return SITE_KIND_STOPPING_SITE
    direct = _normalized_site_kind(raw.get(canonical))
    if direct is not None:
        return direct
    for key, value in raw.items():
        if canonical_charge_state(str(key)) == canonical:
            kind = _normalized_site_kind(value)
            if kind is not None:
                return kind
    return SITE_KIND_STOPPING_SITE


def is_transition_state_for_charge(site: MuonSite, charge_state: str | None) -> bool:
    """Return whether ``site`` is classified as a transition state in ``charge_state``."""

    return site_kind_for_charge(site, charge_state) == SITE_KIND_TRANSITION_STATE


def site_transition_state_charges(site: MuonSite) -> tuple[str, ...]:
    """Return every canonical charge state in which ``site`` is marked as a transition state."""

    raw = site.properties.get(SITE_KINDS_BY_CHARGE_PROPERTY)
    if not isinstance(raw, Mapping):
        return ()
    found: set[str] = set()
    for key, value in raw.items():
        canonical = canonical_charge_state(str(key))
        if canonical and _normalized_site_kind(value) == SITE_KIND_TRANSITION_STATE:
            found.add(canonical)
    order = {state: index for index, state in enumerate(_CHARGE_KIND_ORDER)}
    return tuple(sorted(found, key=lambda state: (order.get(state, len(order)), state)))


def set_site_kind_for_charge(site: MuonSite, charge_state: str, kind: SiteKind) -> None:
    """Store ``kind`` for ``charge_state`` on ``site.properties["site_kinds_by_charge"]``."""

    normalized_kind = _normalized_site_kind(kind)
    if normalized_kind is None:
        raise ValueError(
            f"Unsupported site kind {kind!r}; expected {SITE_KIND_STOPPING_SITE!r} or "
            f"{SITE_KIND_TRANSITION_STATE!r}."
        )
    canonical = canonical_charge_state(charge_state) or POSITIVE_MUON_CHARGE_STATE
    raw = site.properties.get(SITE_KINDS_BY_CHARGE_PROPERTY)
    mapping: dict[str, str] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            key_canonical = canonical_charge_state(str(key))
            val_kind = _normalized_site_kind(value)
            if key_canonical and val_kind is not None:
                mapping[key_canonical] = val_kind
    mapping[canonical] = normalized_kind
    site.properties[SITE_KINDS_BY_CHARGE_PROPERTY] = mapping


@dataclass(slots=True)
class StoppingSite:
    """One distinct muon stopping site or transition state: a durable record with its own id and name.

    A site is one of:

    - one cluster of a relaxation analysis workspace's grouping
      (``origin_kind`` :data:`STOPPING_SITE_CLUSTER_ORIGIN`, with ``workspace_id``,
      ``cluster_index`` and ``grouping``);
    - one relaxed site that no grouped workspace includes
      (:data:`STOPPING_SITE_SINGLE_RELAXATION_ORIGIN`);
    - one unrelaxed UEP electrostatic-potential minimum
      (:data:`STOPPING_SITE_UEP_ORIGIN`), either from a grouped UEP batch search
      or from an orphaned generated UEP cluster site;
    - one transition-state (saddle-point) site
      (:data:`STOPPING_SITE_TRANSITION_STATE_ORIGIN`), unrelaxed, staged or
      relaxed, with ``pinned = False`` always.

    Relaxed records stand on a representative relaxation (``representative_job_id``
    and the :class:`MuonSite` ``representative_site_id``), and ``source_key`` is
    that relaxation's source key, the key downstream rows store. Transition-state
    records carry their pre-stamped canonical ``source_key`` across unrelaxed,
    staged and relaxed states so downstream bindings never shift when their first
    relaxation completes. UEP records carry a ``""`` ``charge_state``,
    ``pinned = False``, their source UEP job id in ``representative_job_id``
    (when known), and a UEP ``source_key``. ``pinned`` marks the sites the Muon
    Sites summary shows; ``stale_reason`` says why a site no longer stands for a
    live cluster, relaxed site, transition state or UEP site. Records are kept
    in step with the project by
    :func:`mufinder.services.stopping_sites.reconcile_stopping_sites` and
    persisted under ``entities/stopping_sites/<id>.json``.
    """

    id: UUID = field(default_factory=uuid4)
    name: str = ""
    name_is_custom: bool = False
    charge_state: str = POSITIVE_MUON_CHARGE_STATE
    host_structure_id: UUID | None = None
    fractional_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    wyckoff_label: str = ""
    multiplicity: int | None = None
    relative_energy_ev: float | None = None
    rank: int = 0
    origin_kind: str = STOPPING_SITE_CLUSTER_ORIGIN
    workspace_id: UUID | None = None
    cluster_index: int | None = None
    grouping: dict[str, Any] = field(default_factory=dict)
    representative_site_id: UUID | None = None
    representative_job_id: UUID | None = None
    source_key: str = ""
    member_job_ids: list[UUID] = field(default_factory=list)
    position_spread_ang: float | None = None
    pinned: bool = False
    stale_reason: str = ""
    notes: str = ""
    created_at: datetime = field(default_factory=utc_now)


#: Default contact hyperfine coupling unit for :class:`MagneticFieldRow`.
DEFAULT_CONTACT_COUPLING_UNIT = "angstrom^-3"
#: Valid contact hyperfine coupling unit identifiers for :class:`MagneticFieldRow`.
VALID_CONTACT_COUPLING_UNITS: tuple[str, ...] = (
    "angstrom^-3",
    "T_per_muB",
    "MHz_per_muB",
)
#: Legacy aliases accepted for :data:`DEFAULT_CONTACT_COUPLING_UNIT`.
CONTACT_COUPLING_UNIT_ALIASES: dict[str, str] = {
    "a^-3": DEFAULT_CONTACT_COUPLING_UNIT,
    "ang^-3": DEFAULT_CONTACT_COUPLING_UNIT,
}


def canonical_contact_coupling_unit(value: object, *, strict: bool = False) -> str:
    """Return the canonical contact-coupling unit for ``value``.

    Normalizes legacy aliases (``"a^-3"``, ``"ang^-3"`` -> ``"angstrom^-3"``).
    With ``strict=True``, raises ``ValueError`` for unrecognized units; otherwise
    falls back to :data:`DEFAULT_CONTACT_COUPLING_UNIT`.
    """

    cleaned = value.strip() if isinstance(value, str) else ""
    if not cleaned:
        return DEFAULT_CONTACT_COUPLING_UNIT
    aliased = CONTACT_COUPLING_UNIT_ALIASES.get(cleaned.lower(), cleaned)
    if aliased in VALID_CONTACT_COUPLING_UNITS:
        return aliased
    if strict:
        raise ValueError(f"Unknown contact coupling unit: {value!r}.")
    return DEFAULT_CONTACT_COUPLING_UNIT


#: Valid range bounds for :class:`MagneticFieldRow` contact-shell settings.
MAX_CONTACT_NEIGHBOURS = 64
MIN_CONTACT_RADIUS_ANG = 0.1
MAX_CONTACT_RADIUS_ANG = 100.0
CONTACT_RADIUS_DECIMALS = 2
#: ``Result.data["owner"]`` prefix for a durable :class:`MagneticFieldRow`.
MAGNETIC_FIELD_ROW_OWNER_PREFIX = "magnetic_field_row:"


def magnetic_field_row_owner(row_id: UUID | str) -> str:
    """Return the ``Result.data["owner"]`` key for magnetic-field row ``row_id``."""

    return f"{MAGNETIC_FIELD_ROW_OWNER_PREFIX}{row_id}"


@dataclass(slots=True)
class SavedMagneticStructure:
    """A durable, host-scoped saved magnetic structure.

    ``model`` holds a serialized ``MagneticStructureModel`` payload. Persisted
    under ``entities/magnetic_structures/<id>.json``.
    """

    id: UUID = field(default_factory=uuid4)
    name: str = ""
    host_structure_id: UUID | None = None
    model: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class SavedSample:
    """A durable, host-scoped saved demagnetizing sample geometry.

    ``sample`` holds a serialized ``DemagnetizingSample`` payload (excluding
    ``"none"``). Persisted under ``entities/magnetic_samples/<id>.json``.
    """

    id: UUID = field(default_factory=uuid4)
    name: str = ""
    host_structure_id: UUID | None = None
    sample: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class MagneticFieldRow:
    """One durable Magnetic Fields calculation row.

    Targets either a catalogue :class:`StoppingSite` (``stopping_site_id``) or a
    manual fractional coordinate (``manual_fractional_position``), paired with a
    :class:`SavedMagneticStructure` and an optional :class:`SavedSample`
    (``None`` means no demagnetizing field). Owned ``Result`` records carry
    ``data["owner"] == magnetic_field_row_owner(row.id)``. Persisted under
    ``entities/magnetic_field_rows/<id>.json``.
    """

    id: UUID = field(default_factory=uuid4)
    label: str = ""
    host_structure_id: UUID | None = None
    stopping_site_id: UUID | None = None
    manual_fractional_position: tuple[float, float, float] | None = None
    magnetic_structure_id: UUID | None = None
    sample_id: UUID | None = None
    include_equivalent_sites: bool = True
    include_distortion: bool = False
    contact_coupling: float = 0.0
    contact_coupling_unit: str = DEFAULT_CONTACT_COUPLING_UNIT
    contact_nnn: int | None = None
    contact_rcont: float | None = None
    use_measured_magnetization: bool = False
    measured_magnetization: tuple[float, float, float] | None = None
    calculated_fingerprint: str | None = None
    last_error: str = ""
    position: int = 0
    legacy_owner: str = ""
    dipolar_tensor_selector: dict[str, Any] = field(default_factory=dict)
    nuclear_relaxation_options: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class ProvenanceRecord:
    """Structured provenance event for reproducibility."""

    id: UUID = field(default_factory=uuid4)
    timestamp: datetime = field(default_factory=utc_now)
    action: str = ""
    workflow_stage: WorkflowStage | None = None
    actor: str = "system"
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    input_entity_ids: list[UUID] = field(default_factory=list)
    output_entity_ids: list[UUID] = field(default_factory=list)
    job_id: UUID | None = None


#: ``Project.recommended_*_method`` value for a default the user typed in
#: directly rather than adopting from a convergence analysis.
MANUAL_DEFAULT_METHOD = "manual"

#: ``Project.recommended_*_method`` value for a default adopted from a
#: convergence analysis.
CONVERGED_DEFAULT_METHOD = "converged"


def normalize_default_method(value: object) -> str | None:
    """Reduce a stored ``recommended_*_method`` value to manual, converged or unset.

    Blank or non-string values are unset. Any value other than ``manual``,
    including the method names older projects stored (``delta-threshold``,
    ``derivative``, ``asymptotic``), means the default came from a convergence
    analysis.
    """

    if not isinstance(value, str) or not value.strip():
        return None
    if value.strip().lower() == MANUAL_DEFAULT_METHOD:
        return MANUAL_DEFAULT_METHOD
    return CONVERGED_DEFAULT_METHOD


#: Saved-project schema version this code writes. Older projects are upgraded
#: on load by ``mufinder.persistence.migrations``.
PROJECT_SCHEMA_VERSION = 11


@dataclass(slots=True)
class Project:
    """Top-level project aggregate."""

    id: UUID = field(default_factory=uuid4)
    name: str = "Untitled Project"
    schema_version: int = PROJECT_SCHEMA_VERSION
    app_version: str = field(default_factory=current_version)
    created_at: datetime = field(default_factory=utc_now)
    modified_at: datetime = field(default_factory=utc_now)
    host_structure_id: UUID | None = None
    magnetic_structure: dict[str, Any] | None = None
    supercell_matrix: list[list[int]] = field(
        default_factory=lambda: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    recommended_cutoff_energy: float | None = None
    recommended_cutoff_method: str | None = None
    recommended_cutoff_energy_threshold: float | None = None
    recommended_cutoff_force_threshold: float | None = None
    recommended_cutoff_stress_threshold: float | None = None
    recommended_cutoff_cell_id: str | None = None
    recommended_cutoff_xc_functional: str | None = None
    recommended_kpoint_grid: tuple[int, int, int] | None = None
    recommended_kpoint_lattice: list[list[float]] | None = None
    recommended_kpoint_method: str | None = None
    recommended_kpoint_energy_threshold: float | None = None
    recommended_kpoint_force_threshold: float | None = None
    recommended_kpoint_stress_threshold: float | None = None
    recommended_kpoint_cell_id: str | None = None
    recommended_kpoint_xc_functional: str | None = None
    recommended_xc_functional: str | None = None
    muon_sites_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str = ""
