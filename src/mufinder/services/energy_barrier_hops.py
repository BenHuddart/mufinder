"""Read-only per-hop records for the Energy Barriers page.

A hop is one generated diffusion path between two relaxed endpoints, keyed by
its path key, or a finished NEB band whose path is no longer eligible. This
module resolves what the project's records say about one hop: its live saddle
link, the seed its NEB job was submitted with, the readouts of a saved
transition state (relaxation, pre-constraint muon force, Hessian verdict, ZPE
and the jobs that own them), and the direct-saddle and NEB energies from
:func:`~mufinder.services.source_candidates.evaluate_path_barriers`.
:func:`energy_barrier_hop_projection` gathers them into one frozen
:class:`EnergyBarrierHopProjection`.

Every function only reads. Inputs that belong to the Energy Barriers controller
(its active definition, its definitions, the band images it caches) are passed
in, so this module depends on nothing above the ``services`` layer and never
imports Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Literal
from uuid import UUID

from mufinder.castep_io.ts_parser import TransitionStateImage
from mufinder.domain.charge_states import (
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
    muon_charge_state_prefix,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    CalculationDefinition,
    Job,
    MuonSite,
    Result,
    StoppingSite,
)
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.persistence.codec import uuid_or_none
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.job_monitoring import job_status_word
from mufinder.services.job_results import parse_numeric
from mufinder.services.project_document import ProjectDocument, job_for_mapping_key
from mufinder.services.project_summary import latest_run_for_job, muon_relaxation_job_for_row
from mufinder.services.quantum_results import (
    DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A,
    HessianSaddleVerdict,
)
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    BarrierEvaluation,
    EnergyBarrierCompletedNebCandidate,
    PhononSourceCandidate,
    PhononZpeSource,
    QuantumSourceCandidate,
    TransitionStateHessianAssessment,
    charge_state_for_job,
    completed_energy_barrier_neb_candidates,
    eligible_energy_barrier_source_candidates,
    energy_barrier_generated_sources,
    energy_barrier_neb_path_source_for_result,
    energy_barrier_neb_result_path_label,
    energy_barrier_neb_sources_by_job_id,
    energy_barrier_source_stale_reason,
    evaluate_path_barriers,
    evaluate_transition_state_hessian,
    find_phonon_job_for_source_key,
    float_from_source,
    muon_relaxation_rows_by_job,
    neb_barrier_energies,
    newest_phonon_results,
    phonon_source_candidate_by_key,
    uuid_from_source,
)
from mufinder.services.stopping_sites import stopping_site_by_key
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

#: The NEB definition parameter that snapshots each submitted job's seed by job id.
NEB_SEED_PROVENANCE_MAPPING = "job_seed_provenance_by_job_id"
#: The row-settings and source fields that hold a path's live saddle link.
SADDLE_LINK_FIELDS = ("saddle_site_id", "saddle_source_key", "saddle_stale_reason")
#: Seeding modes that start a band from a saved transition state.
TRANSITION_STATE_SEEDING_MODES = ("relaxed_ts", "unrelaxed_ts")
#: The seeding mode of a band started from the IDPP interpolation.
AUTO_IDPP_SEEDING_MODE = "auto_idpp"


# --- saddle links and seeds ---------------------------------------------------


def _saddle_link_in(mapping: Mapping[str, object]) -> tuple[object, str, str] | None:
    raw_site_id = mapping.get("saddle_site_id")
    if isinstance(raw_site_id, str) and not raw_site_id.strip():
        raw_site_id = None
    raw_source_key = str(mapping.get("saddle_source_key") or "").strip()
    explicit_stale = str(mapping.get("saddle_stale_reason") or "").strip()
    if raw_site_id is not None or raw_source_key or explicit_stale:
        return raw_site_id, raw_source_key, explicit_stale
    return None


def _row_settings_entry(definition: CalculationDefinition, key: str) -> Mapping[str, object]:
    """Return ``definition``'s stored row-settings entry for path ``key``, else ``{}``."""

    config = definition.parameters.get("configuration", {})
    if not isinstance(config, dict):
        return {}
    raw_rows = config.get("row_settings", {})
    if not isinstance(raw_rows, dict):
        return {}
    entry = raw_rows.get(key, {})
    return entry if isinstance(entry, dict) else {}


def energy_barrier_saddle_link_fields(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    path_definitions: Sequence[CalculationDefinition],
    key: str,
) -> tuple[object, str, str]:
    """Read path ``key``'s ``(saddle_site_id, saddle_source_key, saddle_stale_reason)``.

    Checks ``definition``'s row settings first, then the Energy Barriers form
    state's ``row_settings`` and ``generated_sources``, then the row settings
    and ``sources`` of each of ``path_definitions``. Returns ``(None, "", "")``
    when no store links the path.
    """

    if definition is not None:
        found = _saddle_link_in(_row_settings_entry(definition, key))
        if found is not None:
            return found

    if document is None:
        return None, "", ""

    form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
    if isinstance(form_state, Mapping):
        form_rows = form_state.get("row_settings")
        if isinstance(form_rows, Mapping):
            entry = form_rows.get(key)
            if isinstance(entry, Mapping):
                found = _saddle_link_in(entry)
                if found is not None:
                    return found
        form_sources = form_state.get("generated_sources")
        if isinstance(form_sources, list):
            for source in form_sources:
                if isinstance(source, Mapping) and str(source.get("key", "")).strip() == key:
                    found = _saddle_link_in(source)
                    if found is not None:
                        return found

    for path_def in path_definitions:
        config = path_def.parameters.get("configuration")
        if not isinstance(config, Mapping):
            continue
        if path_def is not definition:
            found = _saddle_link_in(_row_settings_entry(path_def, key))
            if found is not None:
                return found
        raw_sources = config.get("sources")
        if isinstance(raw_sources, list):
            for source in raw_sources:
                if isinstance(source, Mapping) and str(source.get("key", "")).strip() == key:
                    found = _saddle_link_in(source)
                    if found is not None:
                        return found
    return None, "", ""


def resolve_energy_barrier_saddle_link(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    path_definitions: Sequence[CalculationDefinition],
    key: str,
) -> tuple[StoppingSite | None, PhononSourceCandidate | None, str]:
    """Return ``(record, candidate, stale_reason)`` for path ``key``'s live saddle link.

    ``(None, None, "")`` means the path has no link (``Auto (IDPP)``). A link
    whose record is gone, was reclassified as a stopping site or is stale
    returns its reason and no candidate.
    """

    if document is None:
        return None, None, ""
    raw_site_id, raw_source_key, explicit_stale = energy_barrier_saddle_link_fields(
        document, definition, path_definitions, key
    )
    if raw_site_id is None and not raw_source_key and not explicit_stale:
        return None, None, ""

    site_uuid = uuid_or_none(raw_site_id)
    record = document.stopping_sites.get(site_uuid) if site_uuid is not None else None
    if record is None and raw_source_key:
        record = stopping_site_by_key(document, raw_source_key)

    if explicit_stale:
        return record, None, explicit_stale
    if record is None:
        return None, None, "Linked transition state is no longer in the Site catalogue."
    if record.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN:
        return record, None, "Reclassified as a stopping site."
    if record.stale_reason:
        return record, None, record.stale_reason
    candidate = phonon_source_candidate_by_key(
        document, record.source_key, include_unrelaxed_transition_states=True
    )
    return record, candidate, ""


def energy_barrier_job_seed_provenance(
    path_definitions: Sequence[CalculationDefinition], job_id: UUID
) -> dict[str, object]:
    """Return the seed snapshotted for NEB job ``job_id`` when it was submitted, else ``{}``."""

    for definition in path_definitions:
        mapping = definition.parameters.get(NEB_SEED_PROVENANCE_MAPPING)
        if isinstance(mapping, Mapping):
            entry = mapping.get(str(job_id))
            if isinstance(entry, Mapping):
                return dict(entry)
    return {}


def transition_states_held_by_active_nebs(
    document: ProjectDocument,
    neb_definitions: Sequence[CalculationDefinition],
    path_definitions: Sequence[CalculationDefinition],
) -> set[UUID]:
    """Return the transition states an active (queued or running) NEB job depends on.

    For every hop that any of ``neb_definitions`` binds to an active job: the
    transition state it links to (by id, or by the source key it is bound
    under) and the one the job was seeded from. Nothing may reclassify or
    remove one of these until its job ends.
    """

    held: set[UUID] = set()
    source_keys: set[str] = set()
    for definition in neb_definitions:
        mapping = definition.parameters.get("job_ids_by_label")
        if not isinstance(mapping, Mapping):
            continue
        for key in mapping:
            job = job_for_mapping_key(
                document, definition, str(key), calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE
            )
            if job is None or job.status != JobStatus.ACTIVE:
                continue
            raw_id, raw_source_key, _stale = energy_barrier_saddle_link_fields(
                document, definition, path_definitions, str(key)
            )
            if (site_id := uuid_or_none(raw_id)) is not None:
                held.add(site_id)
            if str(raw_source_key or "").strip():
                source_keys.add(str(raw_source_key).strip())
            provenance = energy_barrier_job_seed_provenance(path_definitions, job.id)
            if (seeded := uuid_or_none(provenance.get("seeded_saddle_site_id"))) is not None:
                held.add(seeded)
    if source_keys:
        held.update(
            record.id
            for record in document.stopping_sites.values()
            if record.source_key and record.source_key in source_keys
        )
    return held


def energy_barrier_band_seed_provenance(
    document: ProjectDocument | None,
    band: EnergyBarrierCompletedNebCandidate,
    path_definitions: Sequence[CalculationDefinition],
) -> dict[str, object]:
    """Return the snapshotted seed provenance of a completed NEB band.

    The copy in the band's ``Result.data`` wins; a result without one falls back
    to the snapshot its job was submitted with.
    """

    if isinstance(band.result.data, Mapping) and "seeding_mode" in band.result.data:
        return {
            key: band.result.data.get(key)
            for key in (
                "seeding_mode",
                "seeded_saddle_site_id",
                "seeded_saddle_site_name",
                "seeded_saddle_run_id",
            )
        }
    if document is not None:
        return energy_barrier_job_seed_provenance(path_definitions, band.job.id)
    return {}


def energy_barrier_band_saddle(
    document: ProjectDocument,
    definition: CalculationDefinition | None,
    path_definitions: Sequence[CalculationDefinition],
    key: str,
    seed_prov: Mapping[str, object],
) -> tuple[StoppingSite | None, PhononSourceCandidate | None, str]:
    """Return the saddle a completed band of path ``key`` is evaluated against.

    The live link when the path has one (even a stale one), else the
    transition state the band was seeded from when it is still in the Site
    catalogue as one.
    """

    live_record, live_candidate, live_stale = resolve_energy_barrier_saddle_link(
        document, definition, path_definitions, key
    )
    if live_record is not None or live_stale:
        return live_record, live_candidate, live_stale
    snap_id = uuid_or_none(seed_prov.get("seeded_saddle_site_id"))
    if snap_id is None:
        return None, None, ""
    record = document.stopping_sites.get(snap_id)
    if record is None or record.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN:
        return None, None, ""
    candidate = phonon_source_candidate_by_key(
        document, record.source_key, include_unrelaxed_transition_states=True
    )
    return record, candidate, ""


# --- paths and bands ----------------------------------------------------------


def completed_energy_barrier_bands_by_key(
    document: ProjectDocument | None,
    definitions: Sequence[CalculationDefinition],
) -> dict[str, EnergyBarrierCompletedNebCandidate]:
    """Return each finished band under its path's key, or its result's without a path.

    ``definitions`` are the NEB definitions whose job bindings name the paths;
    when a path has several finished bands, the newest result wins.
    """

    sources = energy_barrier_neb_sources_by_job_id(document, definitions)
    bands: dict[str, EnergyBarrierCompletedNebCandidate] = {}
    for candidate in completed_energy_barrier_neb_candidates(document):
        source = sources.get(candidate.job.id)
        key = (str(source.get("key", "")).strip() if source is not None else "") or candidate.key
        current = bands.get(key)
        if current is None or candidate.result.created_at >= current.result.created_at:
            bands[key] = candidate
    return bands


def energy_barrier_path_charge_state(
    document: ProjectDocument | None, source: Mapping[str, object]
) -> str | None:
    """Return a path source's canonical charge state, deriving legacy rows from their endpoint job."""

    raw = canonical_charge_state(str(source.get("charge_state") or ""))
    if raw:
        return raw
    if document is None:
        return None
    for job_field, run_field in (
        ("reactant_job_id", "reactant_run_id"),
        ("product_job_id", "product_run_id"),
    ):
        job_id = uuid_from_source(source, job_field)
        job = document.jobs.get(job_id) if job_id is not None else None
        if job is None:
            run_id = uuid_from_source(source, run_field)
            run = document.runs.get(run_id) if run_id is not None else None
            if run is not None and run.job_id is not None:
                job = document.jobs.get(run.job_id)
        if job is not None:
            derived = charge_state_for_job(job)
            if derived:
                return derived
    return None


def energy_barrier_band_hop_name(
    document: ProjectDocument | None,
    band: EnergyBarrierCompletedNebCandidate,
    source: Mapping[str, object] | None,
) -> str:
    """Name a finished band without an eligible path by its stored sites and charge state."""

    name = energy_barrier_neb_result_path_label(document, band, source)
    charge_state = str(source.get("charge_state", "")).strip() if source is not None else ""
    return f"{name} · {muon_charge_state_label(charge_state)}" if charge_state else name


# --- saved transition states --------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SaddleRelaxation:
    status: str
    is_active: bool
    row_key: str
    job_id: UUID | None


def _relaxation_row_key(charge_state: str, label: str) -> str:
    return f"{muon_charge_state_prefix(charge_state)}:{label}" if label else ""


def _saved_saddle_relaxation(
    document: ProjectDocument,
    record: StoppingSite,
    muon_site: MuonSite | None,
    charge_state: str,
    candidate: PhononSourceCandidate | None,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]],
) -> _SaddleRelaxation:
    if isinstance(candidate, QuantumSourceCandidate):
        label = str(relax_rows_by_job.get(candidate.job.id, {}).get("label") or "").strip()
        return _SaddleRelaxation(
            "relaxed", False, _relaxation_row_key(charge_state, label), candidate.job.id
        )

    # A staged or in-flight muon relaxation row for this site and charge state.
    if muon_site is not None:
        for definition in document.calculations.values():
            if (
                definition.workflow_stage != WorkflowStage.MUON_RELAXATION
                or definition.calc_type != MUON_RELAXATION_DEFINITION_CALC_TYPE
            ):
                continue
            config = definition.parameters.get("configuration")
            raw_rows = config.get("rows") if isinstance(config, Mapping) else None
            if not isinstance(raw_rows, list):
                continue
            for entry in raw_rows:
                if not isinstance(entry, Mapping):
                    continue
                if uuid_or_none(entry.get("site_id")) != muon_site.id:
                    continue
                row_charge = (
                    canonical_charge_state(str(entry.get("charge_state") or ""))
                    or POSITIVE_MUON_CHARGE_STATE
                )
                if row_charge != charge_state:
                    continue
                row_label = str(entry.get("label") or "").strip()
                row_key = _relaxation_row_key(row_charge, row_label)
                job = (
                    muon_relaxation_job_for_row(document, definition, row_label, row_charge)
                    if row_label
                    else None
                )
                if job is not None:
                    return _SaddleRelaxation(
                        job_status_word(job), job.status == JobStatus.ACTIVE, row_key, job.id
                    )
                return _SaddleRelaxation("staged", False, row_key, None)

    stage = str(record.grouping.get("ts_stage") or "unrelaxed")
    return _SaddleRelaxation(stage, False, "", None)


def _saved_saddle_force(
    document: ProjectDocument,
    candidate: PhononSourceCandidate | None,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]],
) -> tuple[float | None, float, Literal["", "symmetry", "fixed"]]:
    """Return ``(recorded pre-constraint |F_μ|, force tolerance, muon constraint)``."""

    if not isinstance(candidate, QuantumSourceCandidate):
        return None, DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A, ""
    result = (
        document.results.get(candidate.run.result_id)
        if candidate.run.result_id is not None
        else None
    )
    data = result.data if result is not None and isinstance(result.data, Mapping) else {}
    raw_tol = parse_numeric(data.get("geom_force_tol_eV_per_A"))
    tol = (
        float(raw_tol)
        if raw_tol is not None and math.isfinite(raw_tol) and raw_tol > 0.0
        else DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
    )
    force = parse_numeric(data.get("unconstrained_muon_force_eV_per_A"))
    if force is not None and math.isfinite(force):
        return float(force), float(tol), ""
    row_entry = relax_rows_by_job.get(candidate.job.id, {})
    mode = str(row_entry.get("muon_constraint") or "").strip().lower()
    if mode == "symmetry":
        return None, float(tol), "symmetry"
    if mode == "fixed":
        return None, float(tol), "fixed"
    return None, float(tol), ""


@dataclass(frozen=True, slots=True)
class SavedTransitionStateReadout:
    """What the project's records say about one saved transition state.

    ``relaxation_status`` is ``"relaxed"``, the status word of its muon
    relaxation job, ``"staged"`` for a row without a job, or the stage the
    record was saved at. ``relaxation_row_key`` is the charge-qualified
    ``"{prefix}:{label}"`` key of its Muon Sites relaxation row (``""`` when no
    row is known) and ``source_key`` the key Quantum Corrections binds its
    Hessian under. ``recorded_muon_force_eV_per_A`` is the pre-constraint muon
    force the relaxation recorded; ``muon_force_constraint`` names the
    constraint that made it unavailable (``"symmetry"`` or ``"fixed"``).
    ``candidate`` is the relaxed or unrelaxed source the record resolves to.
    """

    site_id: UUID
    name: str
    charge_state: str
    source_key: str
    is_relaxed: bool
    relaxation_status: str
    relaxation_active: bool
    relaxation_row_key: str
    relaxation_job_id: UUID | None
    recorded_muon_force_eV_per_A: float | None
    muon_force_constraint: Literal["", "symmetry", "fixed"]
    force_tolerance_eV_per_A: float
    hessian: TransitionStateHessianAssessment | None
    zpe_eV: float | None
    phonon_job_id: UUID | None
    phonon_job_state: JobStatus | None
    phonon_job_status: str
    phonon_result_id: UUID | None
    phonon_file_recorded: bool
    candidate: PhononSourceCandidate | None = field(default=None, repr=False)

    @property
    def muon_force_eV_per_A(self) -> float | None:
        """The pre-constraint muon force: the recorded one, else the Hessian's when unconstrained."""

        if self.recorded_muon_force_eV_per_A is not None:
            return self.recorded_muon_force_eV_per_A
        if self.muon_force_constraint or self.hessian is None:
            return None
        return self.hessian.effective_force_eV_per_A

    @property
    def hessian_verdict(self) -> HessianSaddleVerdict | None:
        return self.hessian.verdict if self.hessian is not None else None

    @property
    def zpe_source(self) -> PhononZpeSource | None:
        """Whether the Hessian confirms the current geometry (``CURRENT``) or an earlier one."""

        return self.hessian.source_state if self.hessian is not None else None


def saved_transition_state_readout(
    document: ProjectDocument,
    record: StoppingSite,
    *,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]] | None = None,
    newest_phonons: Mapping[UUID, Result] | None = None,
) -> SavedTransitionStateReadout:
    """Read ``record``'s relaxation, pre-constraint force, Hessian verdict and ZPE.

    ``relax_rows_by_job`` and ``newest_phonons`` default to
    :func:`~mufinder.services.source_candidates.muon_relaxation_rows_by_job` and
    :func:`~mufinder.services.source_candidates.newest_phonon_results`; a caller
    reading many records passes them once.
    """

    if relax_rows_by_job is None:
        relax_rows_by_job = muon_relaxation_rows_by_job(document)
    if newest_phonons is None:
        newest_phonons = newest_phonon_results(document)
    charge_state = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
    muon_site = (
        document.sites.get(record.representative_site_id)
        if record.representative_site_id is not None
        else None
    )
    candidate = phonon_source_candidate_by_key(
        document, record.source_key, include_unrelaxed_transition_states=True
    )
    relaxation = _saved_saddle_relaxation(
        document, record, muon_site, charge_state, candidate, relax_rows_by_job
    )
    force, tol, constraint = _saved_saddle_force(document, candidate, relax_rows_by_job)

    phonon_def, phonon_job, phonon_result = find_phonon_job_for_source_key(
        document, record.source_key, completed_results=newest_phonons
    )
    assessment: TransitionStateHessianAssessment | None = None
    zpe: float | None = None
    phonon_file = False
    if phonon_result is not None and isinstance(phonon_result.data, Mapping):
        assessment = evaluate_transition_state_hessian(
            candidate,
            phonon_def,
            phonon_job,
            phonon_result,
            relaxation_force_eV_per_A=force,
            relaxation_force_tol_eV_per_A=tol,
        )
        zpe_ev = parse_numeric(phonon_result.data.get("muon_zpe_total_eV"))
        if zpe_ev is not None and math.isfinite(zpe_ev):
            zpe = float(zpe_ev)
        phonon_file = bool(phonon_result.data.get("phonon_file"))

    return SavedTransitionStateReadout(
        site_id=record.id,
        name=record.name,
        charge_state=charge_state,
        source_key=record.source_key or "",
        is_relaxed=isinstance(candidate, QuantumSourceCandidate),
        relaxation_status=relaxation.status,
        relaxation_active=relaxation.is_active,
        relaxation_row_key=relaxation.row_key,
        relaxation_job_id=relaxation.job_id,
        recorded_muon_force_eV_per_A=force,
        muon_force_constraint=constraint,
        force_tolerance_eV_per_A=tol,
        hessian=assessment,
        zpe_eV=zpe,
        phonon_job_id=phonon_job.id if phonon_job is not None else None,
        phonon_job_state=phonon_job.status if phonon_job is not None else None,
        phonon_job_status=job_status_word(phonon_job) if phonon_job is not None else "",
        phonon_result_id=(
            phonon_result.id
            if phonon_result is not None and isinstance(phonon_result.data, Mapping)
            else None
        ),
        phonon_file_recorded=phonon_file,
        candidate=candidate,
    )


# --- the hop projection -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HopSaddleLink:
    """A hop's live saddle link: a saved transition state, or ``Auto (IDPP)`` when unlinked.

    A link whose record is gone keeps the site id and source key it was stored
    with, and says why it is stale.
    """

    site_id: UUID | None = None
    name: str = ""
    source_key: str = ""
    stale_reason: str = ""

    @property
    def is_auto(self) -> bool:
        """Whether the hop is unlinked, so a band starts from the IDPP interpolation."""

        return self.site_id is None and not self.source_key and not self.stale_reason


@dataclass(frozen=True, slots=True)
class HopSubmittedSeed:
    """The seed a hop's NEB job was submitted with, as snapshotted at submission.

    ``seeding_mode`` is ``"auto_idpp"``, ``"relaxed_ts"`` or ``"unrelaxed_ts"``,
    or ``""`` for a job submitted before seeds were recorded.
    ``saddle_site_name`` is the name recorded at submission, else the
    transition state's current name, else ``""``.
    """

    job_id: UUID
    seeding_mode: str
    saddle_site_id: UUID | None = None
    saddle_site_name: str = ""
    saddle_run_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class HopBarrierEnergies:
    """One route's energies for a hop, in eV, signed as computed.

    ``method`` is ``"direct"`` (a saved transition state against this hop's own
    endpoint runs) or ``"neb"`` (the highest image of the hop's finished band).
    ``comparable`` is ``None`` when the values are read from a band record whose
    endpoints are no longer available to check. ``caveats`` say why energies
    could not be compared; ``notes`` carry the provenance of the ZPE terms.
    ``evaluation`` is the evaluator's full result when there is one.
    """

    method: Literal["direct", "neb"]
    comparable: bool | None
    forward_eV: float | None = None
    reverse_eV: float | None = None
    forward_with_zpe_eV: float | None = None
    reverse_with_zpe_eV: float | None = None
    endpoint_delta_eV: float | None = None
    caveats: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    evaluation: BarrierEvaluation | None = None


@dataclass(frozen=True, slots=True)
class EnergyBarrierHopProjection:
    """Everything the project's records give for one Energy Barriers hop.

    ``name`` is the hop's name as the page's row gives it. ``stale_reason`` is
    why the hop's endpoints cannot be submitted (``""`` when they can).
    ``is_result_only`` marks a finished band whose path is no longer eligible.
    ``link`` is the live saddle link and ``submitted_seed`` the seed the hop's
    NEB job was submitted with, kept apart so both show when they differ.
    ``saddle`` reads the linked saved transition state. ``direct`` and ``neb``
    are the direct-saddle and NEB energies; every energy relative to the initial
    site is relative to ``initial_run_id``, this hop's own initial endpoint run.
    ``neb_geometries_differ`` is true when the band's peak is not the live
    linked saddle's geometry. A result-only band takes its length, charge
    state, endpoint runs and saddle link from the path its job was submitted
    for. ``band_key`` is the finished band's key, the band
    revision the page tracks.
    """

    key: str
    name: str
    length_ang: float | None
    charge_state: str | None
    initial_run_id: UUID | None
    final_run_id: UUID | None
    is_result_only: bool
    stale_reason: str
    link: HopSaddleLink
    submitted_seed: HopSubmittedSeed | None
    saddle: SavedTransitionStateReadout | None
    direct: HopBarrierEnergies | None
    neb: HopBarrierEnergies | None
    neb_geometries_differ: bool
    neb_job_id: UUID | None
    neb_job_state: JobStatus | None
    neb_job_status: str
    band_key: str

    @property
    def is_stale(self) -> bool:
        return bool(self.stale_reason)

    @property
    def seed_differs_from_link(self) -> bool:
        """Whether the submitted seed is known and is not the saddle the hop links now.

        A seed recorded without a mode, or as a transition state without its
        site, is unknown and never reads as differing.
        """

        seed = self.submitted_seed
        if seed is None or not seed.seeding_mode:
            return False
        if seed.seeding_mode in TRANSITION_STATE_SEEDING_MODES:
            return seed.saddle_site_id is not None and seed.saddle_site_id != self.link.site_id
        return not self.link.is_auto


def _submitted_seed(
    document: ProjectDocument, job_id: UUID, provenance: Mapping[str, object]
) -> HopSubmittedSeed:
    mode = str(provenance.get("seeding_mode") or "").strip()
    site_id = uuid_or_none(provenance.get("seeded_saddle_site_id"))
    name = str(provenance.get("seeded_saddle_site_name") or "").strip()
    if not name and site_id is not None:
        record = document.stopping_sites.get(site_id)
        name = record.name.strip() if record is not None else ""
    return HopSubmittedSeed(
        job_id=job_id,
        seeding_mode=mode,
        saddle_site_id=site_id if mode in TRANSITION_STATE_SEEDING_MODES else None,
        saddle_site_name=name if mode in TRANSITION_STATE_SEEDING_MODES else "",
        saddle_run_id=(
            uuid_or_none(provenance.get("seeded_saddle_run_id"))
            if mode in TRANSITION_STATE_SEEDING_MODES
            else None
        ),
    )


def _energies(
    method: Literal["direct", "neb"],
    evaluation: BarrierEvaluation,
    band_data: Mapping[str, object] | None = None,
) -> HopBarrierEnergies:
    forward = evaluation.classical_forward_eV
    reverse = evaluation.classical_reverse_eV
    delta = evaluation.endpoint_delta_eV
    if forward is None and band_data is not None:
        # A band whose images cannot be read gives its stored energies, as its row does.
        forward, reverse, delta = neb_barrier_energies(band_data)
    return HopBarrierEnergies(
        method=method,
        comparable=evaluation.comparable,
        forward_eV=forward,
        reverse_eV=reverse,
        forward_with_zpe_eV=evaluation.quantum_forward_eV,
        reverse_with_zpe_eV=evaluation.quantum_reverse_eV,
        endpoint_delta_eV=delta,
        caveats=evaluation.incomparability_reasons,
        notes=evaluation.provenance_notes,
        evaluation=evaluation,
    )


def _band_record_energies(band_data: Mapping[str, object]) -> HopBarrierEnergies:
    forward, reverse, delta = neb_barrier_energies(band_data)
    return HopBarrierEnergies(
        method="neb",
        comparable=None,
        forward_eV=forward,
        reverse_eV=reverse,
        endpoint_delta_eV=delta,
    )


def _endpoint_energy_run_id(
    document: ProjectDocument, endpoint: QuantumSourceCandidate
) -> UUID | None:
    """Return the run whose energy a stored endpoint carries.

    A stored endpoint keyed by its bare site id carries the site's own energy,
    which follows the site's current relaxation link; another charge state's
    carries its job's latest run.
    """

    if endpoint.key == str(endpoint.site.id):
        return endpoint.site.relaxation_run_id
    run = latest_run_for_job(document, endpoint.job.id)
    return run.id if run is not None else None


def endpoint_rerun_reasons(
    document: ProjectDocument, reactant: QuantumSourceCandidate, product: QuantumSourceCandidate
) -> tuple[str, ...]:
    """Say which of a hop's endpoints was relaxed again since the hop was generated.

    Empty when both endpoints' energies still come from the hop's own runs; a direct
    barrier is withheld otherwise.
    """

    reasons: list[str] = []
    for role, endpoint in (("initial", reactant), ("final", product)):
        if _endpoint_energy_run_id(document, endpoint) != endpoint.run.id:
            reasons.append(
                f"The {role} site was relaxed again after this hop was generated; "
                f"its energy is no longer from this hop's {role} run."
            )
    return tuple(reasons)


def energy_barrier_hop_projection(
    document: ProjectDocument,
    key: str,
    *,
    definition: CalculationDefinition | None,
    definitions: Sequence[CalculationDefinition],
    path_definitions: Sequence[CalculationDefinition],
    band_images: Callable[[Result], Sequence[TransitionStateImage] | None],
    output_directory: Callable[[Job], Path | None] | None = None,
) -> EnergyBarrierHopProjection | None:
    """Return what the project's records give for Energy Barriers hop ``key``.

    ``definition`` is the active NEB definition (its job bindings and row
    settings come first), ``definitions`` every NEB definition and
    ``path_definitions`` every definition that can hold generated paths.
    ``band_images`` reads a finished band's images. Returns ``None`` for a key
    the page has no row for. Only reads.

    Direct-saddle energies are evaluated against the hop's own endpoint runs,
    never another endpoint. When they are not comparable, or an endpoint was
    relaxed again so its energy is no longer from the hop's own run, the values
    are ``None`` and ``direct.caveats`` say why.
    """

    key = str(key).strip()
    candidates = eligible_energy_barrier_source_candidates(document)
    candidate = next((item for item in candidates if item.key == key), None)
    bands = completed_energy_barrier_bands_by_key(document, definitions)
    band = bands.get(key)
    raw_source = next(
        (
            source
            for source in energy_barrier_generated_sources(document)
            if str(source.get("key", "")).strip() == key
        ),
        None,
    )

    job = job_for_mapping_key(document, definition, key, calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
    band_data: Mapping[str, object] = (
        band.result.data if band is not None and isinstance(band.result.data, Mapping) else {}
    )

    if candidate is not None:
        name = energy_barrier_hop_names(document, candidates)[key]
        length_ang: float | None = candidate.path.length_ang
        charge_state = charge_state_for_job(candidate.reactant.job)
        initial_run_id: UUID | None = candidate.reactant.run.id
        final_run_id: UUID | None = candidate.product.run.id
        stale_reason = (
            ""
            if band is not None or job is not None
            else energy_barrier_source_stale_reason(document, raw_source or {})
        )
        neb_job = job if job is not None else (band.job if band is not None else None)
        path_key = key
    elif band is not None:
        # Named as its row is; everything else from the path the band's job was
        # submitted for, which outlives the generated path.
        source = energy_barrier_neb_sources_by_job_id(document, definitions).get(band.job.id)
        name = energy_barrier_band_hop_name(document, band, source)
        snapshot = energy_barrier_neb_path_source_for_result(document, band.result)
        length_ang = float_from_source(snapshot, "path_length_ang") if snapshot else None
        charge_state = energy_barrier_path_charge_state(document, snapshot) if snapshot else None
        initial_run_id = uuid_from_source(snapshot, "reactant_run_id") if snapshot else None
        final_run_id = uuid_from_source(snapshot, "product_run_id") if snapshot else None
        stale_reason = ""
        neb_job = band.job
        path_key = (str(snapshot.get("key", "")).strip() if snapshot else "") or key
    else:
        return None

    live_record, live_candidate, saddle_stale = resolve_energy_barrier_saddle_link(
        document, definition, path_definitions, path_key
    )
    if live_record is not None:
        link = HopSaddleLink(
            site_id=live_record.id,
            name=live_record.name,
            source_key=live_record.source_key or "",
            stale_reason=saddle_stale,
        )
    else:
        # A link whose record is gone keeps the identity it was stored with.
        raw_site_id, raw_source_key, _stale = energy_barrier_saddle_link_fields(
            document, definition, path_definitions, path_key
        )
        link = HopSaddleLink(
            site_id=uuid_or_none(raw_site_id),
            source_key=raw_source_key,
            stale_reason=saddle_stale,
        )

    seed: HopSubmittedSeed | None = None
    seed_prov: dict[str, object] = {}
    if band is not None:
        seed_prov = energy_barrier_band_seed_provenance(document, band, path_definitions)
    if neb_job is not None:
        if band is not None and band.job.id == neb_job.id:
            submitted = seed_prov
        else:
            submitted = energy_barrier_job_seed_provenance(path_definitions, neb_job.id)
        seed = _submitted_seed(document, neb_job.id, submitted)

    saddle = (
        saved_transition_state_readout(document, live_record)
        if live_record is not None
        and live_record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        else None
    )

    direct: HopBarrierEnergies | None = None
    neb: HopBarrierEnergies | None = None
    geometries_differ = False
    if candidate is not None and not stale_reason:
        if band is not None:
            _eff_record, eff_candidate, eff_stale = energy_barrier_band_saddle(
                document, definition, path_definitions, key, seed_prov
            )
        else:
            eff_candidate, eff_stale = live_candidate, saddle_stale
        effective_saddle = None if eff_stale else eff_candidate
        if band is not None or effective_saddle is not None:
            summary = evaluate_path_barriers(
                document,
                reactant=candidate.reactant,
                product=candidate.product,
                saddle=effective_saddle,
                neb_result=band.result if band is not None else None,
                neb_images=band_images(band.result) if band is not None else None,
                output_directory=output_directory,
            )
            # A live link is the saddle evaluated, with or without a band; the
            # direct route belongs to it, never to a seed the hop no longer links.
            if summary.direct_saddle is not None and live_record is not None and not saddle_stale:
                rerun = endpoint_rerun_reasons(document, candidate.reactant, candidate.product)
                direct = (
                    HopBarrierEnergies(method="direct", comparable=False, caveats=rerun)
                    if rerun
                    else _energies("direct", summary.direct_saddle)
                )
            if band is not None and summary.neb_peak is not None:
                neb = _energies("neb", summary.neb_peak, band_data)
                # Only a live link is "the linked saddle"; a band evaluated
                # against its unlinked seed has none to differ from.
                geometries_differ = (
                    summary.geometries_differ and live_record is not None and not saddle_stale
                )
    elif band is not None:
        neb = _band_record_energies(band_data)

    return EnergyBarrierHopProjection(
        key=key,
        name=name,
        length_ang=length_ang,
        charge_state=charge_state,
        initial_run_id=initial_run_id,
        final_run_id=final_run_id,
        is_result_only=candidate is None,
        stale_reason=stale_reason,
        link=link,
        submitted_seed=seed,
        saddle=saddle,
        direct=direct,
        neb=neb,
        neb_geometries_differ=geometries_differ,
        neb_job_id=neb_job.id if neb_job is not None else None,
        neb_job_state=neb_job.status if neb_job is not None else None,
        neb_job_status=job_status_word(neb_job) if neb_job is not None else "",
        band_key=band.key if band is not None else "",
    )


__all__ = [
    "AUTO_IDPP_SEEDING_MODE",
    "NEB_SEED_PROVENANCE_MAPPING",
    "SADDLE_LINK_FIELDS",
    "TRANSITION_STATE_SEEDING_MODES",
    "EnergyBarrierHopProjection",
    "HopBarrierEnergies",
    "HopSaddleLink",
    "HopSubmittedSeed",
    "SavedTransitionStateReadout",
    "completed_energy_barrier_bands_by_key",
    "energy_barrier_band_hop_name",
    "energy_barrier_band_saddle",
    "energy_barrier_band_seed_provenance",
    "energy_barrier_hop_projection",
    "energy_barrier_job_seed_provenance",
    "energy_barrier_path_charge_state",
    "energy_barrier_saddle_link_fields",
    "resolve_energy_barrier_saddle_link",
    "saved_transition_state_readout",
]
