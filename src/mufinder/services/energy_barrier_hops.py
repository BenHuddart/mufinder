"""Read-only per-hop records for the Energy Barriers page.

A hop is one generated diffusion path between two relaxed endpoints, keyed by
its path key, or a finished NEB band whose path is no longer eligible. This
module resolves what the project's records say about one hop: its live saddle
link, the seed its NEB job was submitted with, the readouts of a saved
transition state (relaxation, pre-constraint muon force, Hessian verdict, ZPE
and the jobs that own them) and what it allows, the direct-saddle and NEB
energies from :func:`~mufinder.services.source_candidates.evaluate_path_barriers`,
and the hop's own NEB band across every NEB definition
(:func:`energy_barrier_neb_line`). What another page owns comes from that
page's query: a transition state's relaxation from
:func:`~mufinder.services.site_relaxations.site_relaxation_line` and every muon
Hessian from :func:`~mufinder.services.muon_hessians.muon_hessian_line`. The
Hops table's rules for a hop's status, farms and peak promotion live here too
(:func:`energy_barrier_hop_row_state`, :func:`energy_barrier_row_farms`,
:func:`band_has_strict_interior_peak`), so the table and the step card agree.
:func:`energy_barrier_hop_projection` gathers them into one frozen
:class:`EnergyBarrierHopProjection`.

Every function only reads. Inputs that belong to the Energy Barriers controller
(its active definition, its definitions, the band images it caches) are passed
in, so this module depends on nothing above the ``services`` layer and never
imports Qt.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
from uuid import UUID

from mufinder.castep_io.ts_parser import TransitionStateImage
from mufinder.domain.charge_states import (
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    SITE_KIND_STOPPING_SITE,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    CalculationDefinition,
    Job,
    Result,
    StoppingSite,
    Structure,
    as_aware_utc,
)
from mufinder.persistence.codec import uuid_or_none
from mufinder.science.energy_barriers import (
    SITE_IMAGE_MATCH_TOLERANCE_ANG,
    TransitionStateCandidate,
    TransitionStateDiscovery,
    catalogue_site_candidates,
    catalogue_site_matches,
)
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.job_monitoring import (
    ACTIVE_JOB_STATUS_WORDS,
    OwnerDisposition,
    job_status_word,
    owner_disposition_for_job,
    row_status_word,
)
from mufinder.services.job_paths import JobInputOwners
from mufinder.services.muon_hessians import (
    MuonHessianLine,
    muon_hessian_line,
    recorded_relaxation_muon_force,
)
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    definitions_for_stage,
    job_for_mapping_key,
    num_farms_from_extras,
    row_settings_entry,
)
from mufinder.services.project_summary import latest_run_for_job
from mufinder.services.quantum_results import (
    PHONON_SCOPE_MUON_ONLY,
    HessianSaddleVerdict,
    HessianVerdictKind,
)
from mufinder.services.site_relaxations import SiteRelaxationLine, site_relaxation_line
from mufinder.services.source_candidates import (
    stored_hop_charge_state,
    ENERGY_BARRIERS_FORM_STATE_KEY,
    BarrierEvaluation,
    EnergyBarrierCompletedNebCandidate,
    EnergyBarrierSourceCandidate,
    PhononSourceCandidate,
    PhononZpeSource,
    QuantumSourceCandidate,
    TransitionStateHessianAssessment,
    charge_state_for_job,
    completed_energy_barrier_neb_candidates,
    eligible_energy_barrier_source_candidates,
    eligible_phonon_source_candidates,
    energy_barrier_generated_sources,
    energy_barrier_neb_path_source_for_result,
    energy_barrier_neb_result_path_label,
    energy_barrier_neb_sources_by_job_id,
    energy_barrier_source_stale_reason,
    compare_relaxation_comparability,
    eligible_quantum_source_candidates,
    evaluate_path_barriers,
    invalid_hop_explanation,
    float_from_source,
    muon_relaxation_rows_by_job,
    neb_barrier_energies,
    newest_phonon_results,
    phonon_source_candidate_by_key,
    phonon_source_is_transition_state,
    strict_interior_neb_peak,
    uuid_from_source,
)
from mufinder.services.stopping_sites import (
    preview_stopping_site_kind_change,
    site_record_names,
    stopping_site_by_key,
    stopping_sites_by_key,
)
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
)

#: The status of a hop without a job that Add hops found is not a hop under the symmetry.
INVALID_HOP_STATUS = "not valid"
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


SaddleLink = tuple[StoppingSite | None, PhononSourceCandidate | None, str]
_SourceIndex = dict[int, dict[str, tuple[object, str, str]]]


def _source_link(sources: object, key: str, index: _SourceIndex | None):
    """Preserve the first linked duplicate, skipping empty and malformed entries."""
    if not isinstance(sources, list):
        return None
    if index is not None and id(sources) in index:
        return index[id(sources)].get(key)
    links = {}
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        name = str(source.get("key", "")).strip()
        if index is None and name != key:
            continue
        link = _saddle_link_in(source)
        if link is not None:
            if index is None:
                return link
            links.setdefault(name, link)
    if index is not None:
        index[id(sources)] = links
    return links.get(key)


@dataclass(slots=True)
class HopSaddles:
    """Read live saddle links for one table build and one owning definition.

    The document retains each source list throughout this synchronous pass.
    Never keep the indexes across edits or use them for another definition.
    """

    document: ProjectDocument | None
    definition: CalculationDefinition | None
    path_definitions: Sequence[CalculationDefinition]
    _index: _SourceIndex = field(default_factory=dict, init=False)
    _resolved: dict[str, SaddleLink] = field(default_factory=dict, init=False)

    def resolve(self, key: str) -> SaddleLink:
        if key not in self._resolved:
            self._resolved[key] = resolve_energy_barrier_saddle_link(
                self.document, self.definition, self.path_definitions, key, source_index=self._index
            )
        return self._resolved[key]


def energy_barrier_saddle_link_fields(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    path_definitions: Sequence[CalculationDefinition],
    key: str,
    *,
    source_index: _SourceIndex | None = None,
) -> tuple[object, str, str]:
    """Read path ``key``'s ``(saddle_site_id, saddle_source_key, saddle_stale_reason)``.

    Checks ``definition``'s row settings first, then the Energy Barriers form
    state's ``row_settings`` and ``generated_sources``, then the row settings
    and ``sources`` of each of ``path_definitions``. Returns ``(None, "", "")``
    when no store links the path.
    """

    if definition is not None:
        found = _saddle_link_in(row_settings_entry(definition, key))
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
        found = _source_link(form_state.get("generated_sources"), key, source_index)
        if found is not None:
            return found

    for path_def in path_definitions:
        config = path_def.parameters.get("configuration")
        if not isinstance(config, Mapping):
            continue
        if path_def is not definition:
            found = _saddle_link_in(row_settings_entry(path_def, key))
            if found is not None:
                return found
        found = _source_link(config.get("sources"), key, source_index)
        if found is not None:
            return found
    return None, "", ""


def resolve_energy_barrier_saddle_link(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    path_definitions: Sequence[CalculationDefinition],
    key: str,
    *,
    source_index: _SourceIndex | None = None,
) -> tuple[StoppingSite | None, PhononSourceCandidate | None, str]:
    """Return ``(record, candidate, stale_reason)`` for path ``key``'s live saddle link.

    ``(None, None, "")`` means the path has no link (``Auto (IDPP)``). A link
    whose record is gone, was reclassified as a stopping site or is stale
    returns its reason and no candidate.
    """

    if document is None:
        return None, None, ""
    raw_site_id, raw_source_key, explicit_stale = energy_barrier_saddle_link_fields(
        document, definition, path_definitions, key, source_index=source_index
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


def hops_linking_transition_state(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    path_definitions: Sequence[CalculationDefinition],
    site_id: UUID,
) -> tuple[str, ...]:
    """The keys of the generated hops whose live saddle link resolves to transition state ``site_id``.

    Resolved as :func:`resolve_energy_barrier_saddle_link` resolves each hop's
    link (by id or by source key); a stale link is not live.
    """

    if document is None:
        return ()
    keys: list[str] = []
    for candidate in eligible_energy_barrier_source_candidates(document):
        record, _candidate, stale = resolve_energy_barrier_saddle_link(
            document, definition, path_definitions, candidate.key
        )
        if record is not None and record.id == site_id and not stale:
            keys.append(candidate.key)
    return tuple(keys)


def hops_through_site(document: ProjectDocument | None, source_key: str) -> tuple[str, ...]:
    """The keys of the generated hops that start or end at the site under ``source_key``.

    An endpoint's muon Hessian is that site's, so every one of these hops
    uses it. ``source_key`` is charge-qualified, as Quantum Corrections binds
    it: the site in its other charge state is another source.
    """

    if document is None or not source_key:
        return ()
    return tuple(
        candidate.key
        for candidate in eligible_energy_barrier_source_candidates(document)
        if source_key in (candidate.reactant.key, candidate.product.key)
    )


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
    *,
    live_link: SaddleLink | None = None,
) -> tuple[StoppingSite | None, PhononSourceCandidate | None, str]:
    """Return the saddle a completed band of path ``key`` is evaluated against.

    The live link when the path has one (even a stale one), else the
    transition state the band was seeded from when it is still in the Site
    catalogue as one.
    """

    live_record, live_candidate, live_stale = (
        live_link
        if live_link is not None
        else resolve_energy_barrier_saddle_link(document, definition, path_definitions, key)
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


def energy_barrier_neb_definitions(
    document: ProjectDocument,
) -> tuple[CalculationDefinition | None, list[CalculationDefinition]]:
    """Return the Energy Barriers page's active NEB definition and every NEB definition.

    The active one is the newest, as the page takes it.
    """

    return (
        active_definition(
            document, WorkflowStage.ENERGY_BARRIERS, calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE
        ),
        definitions_for_stage(
            document, WorkflowStage.ENERGY_BARRIERS, calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE
        ),
    )


def energy_barrier_hop_keeps_status(
    document: ProjectDocument,
    key: str,
    *,
    definition: CalculationDefinition | None,
    definitions: Sequence[CalculationDefinition],
    bands: Mapping[str, object] | None = None,
) -> bool:
    """Whether hop ``key`` keeps its NEB job's status whatever becomes of its sites.

    True for a hop with a job in the active NEB ``definition`` or a finished band
    from any of ``definitions``. ``bands`` are
    :func:`completed_energy_barrier_bands_by_key`, when already read.
    """

    key = str(key).strip()
    if not key:
        return False
    if (
        job_for_mapping_key(document, definition, key, calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
        is not None
    ):
        return True
    if bands is None:
        bands = completed_energy_barrier_bands_by_key(document, definitions)
    return key in bands


def energy_barrier_hop_stale_reason(
    document: ProjectDocument,
    source: Mapping[str, object],
    *,
    definition: CalculationDefinition | None,
    definitions: Sequence[CalculationDefinition],
    bands: Mapping[str, object] | None = None,
) -> str:
    """Why generated hop ``source`` reads stale on its row, ``""`` when it does not.

    A hop that keeps its status (:func:`energy_barrier_hop_keeps_status`) reads no
    stale reason; any other hop reads its source's
    (:func:`energy_barrier_source_stale_reason`). The row status, and what
    reclassifying a site says it does to a hop, both follow this.
    """

    if energy_barrier_hop_keeps_status(
        document,
        str(source.get("key", "")),
        definition=definition,
        definitions=definitions,
        bands=bands,
    ):
        return ""
    return energy_barrier_source_stale_reason(document, source)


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

    return stored_hop_charge_state(document, source)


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
class SavedTransitionStateReadout:
    """What the project's records say about one saved transition state.

    ``relaxation`` is where ``Muon Sites > Relaxations`` stands on relaxing it
    (:func:`~mufinder.services.site_relaxations.site_relaxation_line`) and
    ``hessian_line`` where Quantum Corrections stands on its muon Hessian
    (:func:`~mufinder.services.muon_hessians.muon_hessian_line`, asked for a
    muon-only Hessian). The other fields read them: ``relaxation_status`` is
    ``"relaxed"``, the status word of its relaxation job, ``"staged"`` for a
    row not yet run, or the stage the record was saved at;
    ``relaxation_row_key`` is the charge-qualified ``"{prefix}:{label}"`` key
    of its Muon Sites row (``""`` when no row is known) and ``source_key`` the
    key Quantum Corrections binds its Hessian under.
    ``recorded_muon_force_eV_per_A`` is the pre-constraint muon force the
    relaxation recorded; ``muon_force_constraint`` names the constraint that
    made it unavailable (``"symmetry"`` or ``"fixed"``). ``candidate`` is the
    relaxed or unrelaxed source the record resolves to.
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
    relaxation: SiteRelaxationLine | None = field(default=None, repr=False)
    hessian_line: MuonHessianLine | None = field(default=None, repr=False)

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


def _relaxation_status_word(record: StoppingSite, line: SiteRelaxationLine) -> str:
    if line.disposition is OwnerDisposition.USABLE:
        return "relaxed"
    if line.disposition in (OwnerDisposition.ACTIVE, OwnerDisposition.ENDED):
        return line.status
    if line.disposition is OwnerDisposition.STAGED:
        return "staged"
    return str(record.grouping.get("ts_stage") or "unrelaxed")


def saved_transition_state_readout(
    document: ProjectDocument,
    record: StoppingSite,
    *,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]] | None = None,
    newest_phonons: Mapping[UUID, Result] | None = None,
    candidates: Mapping[str, PhononSourceCandidate] | None = None,
) -> SavedTransitionStateReadout:
    """Read ``record``'s relaxation, pre-constraint force, Hessian verdict and ZPE.

    ``relax_rows_by_job``, ``newest_phonons`` and ``candidates`` default to
    :func:`~mufinder.services.source_candidates.muon_relaxation_rows_by_job`,
    :func:`~mufinder.services.source_candidates.newest_phonon_results` and every
    phonon source by key; a caller reading many records passes them once.
    """

    if relax_rows_by_job is None:
        relax_rows_by_job = muon_relaxation_rows_by_job(document)
    if newest_phonons is None:
        newest_phonons = newest_phonon_results(document)
    charge_state = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
    candidate = (
        candidates.get(record.source_key or "")
        if candidates is not None
        else phonon_source_candidate_by_key(
            document, record.source_key, include_unrelaxed_transition_states=True
        )
    )
    relaxation = site_relaxation_line(
        document,
        record.representative_site_id,
        charge_state,
        relaxed=candidate if isinstance(candidate, QuantumSourceCandidate) else None,
        relax_rows_by_job=relax_rows_by_job,
    )
    force, tol, constraint = recorded_relaxation_muon_force(document, candidate, relax_rows_by_job)
    hessian = muon_hessian_line(
        document,
        record.source_key or "",
        role="saddle",
        requested_scope=PHONON_SCOPE_MUON_ONLY,
        newest_phonons=newest_phonons,
        relax_rows_by_job=relax_rows_by_job,
        # The source was resolved above: the Hessian query need not search for it again.
        candidates=(
            candidates
            if candidates is not None
            else ({record.source_key: candidate} if candidate is not None else {})
        ),
    )

    return SavedTransitionStateReadout(
        site_id=record.id,
        name=record.name,
        charge_state=charge_state,
        source_key=record.source_key or "",
        is_relaxed=isinstance(candidate, QuantumSourceCandidate),
        relaxation_status=_relaxation_status_word(record, relaxation),
        relaxation_active=relaxation.disposition is OwnerDisposition.ACTIVE,
        relaxation_row_key=relaxation.row_key,
        relaxation_job_id=relaxation.job_id,
        recorded_muon_force_eV_per_A=force,
        muon_force_constraint=constraint,
        force_tolerance_eV_per_A=tol,
        hessian=hessian.assessment,
        zpe_eV=hessian.zpe_eV,
        phonon_job_id=hessian.job_id,
        phonon_job_state=hessian.job_state,
        phonon_job_status=hessian.status,
        phonon_result_id=hessian.result_id,
        phonon_file_recorded=hessian.phonon_file_recorded,
        candidate=candidate,
        relaxation=relaxation,
        hessian_line=hessian,
    )


@dataclass(frozen=True, slots=True)
class SavedTransitionStateActions:
    """What a saved transition state allows now: stage its relaxation, nudge it, mark it.

    ``held_by_running_neb``: a hop whose NEB job is active links it or was
    seeded from it, so nothing may reclassify or remove it until that job ends.
    ``stage_unavailable_reason`` says why ``can_stage`` is false, ``""`` when
    it is true.
    """

    can_stage: bool = False
    stage_unavailable_reason: str = ""
    can_nudge: bool = False
    can_mark: bool = False
    held_by_running_neb: bool = False


def saved_transition_state_actions(
    document: ProjectDocument,
    readout: SavedTransitionStateReadout,
    *,
    held_by_running_neb: bool = False,
) -> SavedTransitionStateActions:
    """The one home of the rules for a saved transition state's actions.

    The Energy Barriers step card and the Choose transition state window's
    saved table both read them. Staging needs a transition state that is
    neither relaxed nor relaxing; nudging needs a current Hessian with more
    than one unstable mode and its phonon file; marking as a stopping site
    needs a relaxed one that is not a saddle by its Hessian and that the Site
    catalogue would reclassify.

    Staging also needs ``Muon Sites > Relaxations`` to have no row for it yet
    (once it has one, the row is relaxed from there or from the step card) and
    a site to stage.
    """

    verdict = readout.hessian_verdict
    verdict_kind = verdict.kind if verdict is not None else None
    can_nudge = (
        readout.zpe_source is PhononZpeSource.CURRENT
        and verdict_kind is HessianVerdictKind.HIGHER_ORDER_SADDLE
        and readout.phonon_file_recorded
    )
    can_mark = (
        readout.is_relaxed
        and verdict_kind
        not in (HessianVerdictKind.FIRST_ORDER_SADDLE, HessianVerdictKind.HIGHER_ORDER_SADDLE)
        and preview_stopping_site_kind_change(
            document, readout.site_id, SITE_KIND_STOPPING_SITE
        ).can_change
    )
    line = readout.relaxation
    disposition = line.disposition if line is not None else OwnerDisposition.MISSING
    if readout.is_relaxed:
        stage_reason = "This transition state is already relaxed."
    elif disposition is OwnerDisposition.INELIGIBLE and line is not None:
        stage_reason = line.reason
    elif disposition is not OwnerDisposition.MISSING or readout.relaxation_active:
        stage_reason = "This transition state is already staged in Muon Sites > Relaxations."
    else:
        stage_reason = ""
    return SavedTransitionStateActions(
        can_stage=not stage_reason,
        stage_unavailable_reason=stage_reason,
        can_nudge=can_nudge,
        can_mark=can_mark,
        held_by_running_neb=held_by_running_neb,
    )


# --- the hop's NEB band and its row rules ------------------------------------


@dataclass(frozen=True, slots=True)
class EnergyBarrierNebLine:
    """Where one hop's NEB band stands with the Energy Barriers table.

    ``disposition`` is one of :class:`~mufinder.services.job_monitoring.OwnerDisposition`:
    ``missing`` without a job, ``staged`` for a job written but not submitted,
    ``active``, ``ended``, or ``usable`` for a finished band (``band_key``).
    ``definition_id`` is the NEB definition binding ``job_id``, and
    ``in_active_definition`` whether that is the table's active one (a job an
    earlier configuration ran is still the hop's). A hop whose endpoints are
    stale and that has no job is ``ineligible`` with ``reason``.
    """

    key: str
    disposition: OwnerDisposition
    job_id: UUID | None = None
    job_state: JobStatus | None = None
    status: str = ""
    definition_id: UUID | None = None
    in_active_definition: bool = False
    band_key: str = ""
    reason: str = ""


def energy_barrier_neb_line(
    document: ProjectDocument,
    key: str,
    *,
    definition: CalculationDefinition | None,
    definitions: Sequence[CalculationDefinition],
    band: EnergyBarrierCompletedNebCandidate | None = None,
    stale_reason: str = "",
) -> EnergyBarrierNebLine:
    """Return where hop ``key``'s NEB band stands, across every NEB definition.

    The active ``definition``'s binding decides, as it does for the hop's row;
    without one, the newest other definition of ``definitions`` that binds a
    job for ``key``; without any, the finished ``band`` the hop has under its
    key (a band whose binding is gone). A completed job reads the band of its
    own result. Only reads.
    """

    others = sorted(
        (item for item in definitions if item is not definition),
        key=lambda item: (as_aware_utc(item.created_at), str(item.id)),
        reverse=True,
    )
    for candidate_definition in (definition, *others):
        job = job_for_mapping_key(
            document, candidate_definition, key, calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE
        )
        if job is None or candidate_definition is None:
            continue
        disposition = owner_disposition_for_job(job)
        band_key = ""
        if disposition is OwnerDisposition.USABLE:
            own_band = (
                band
                if band is not None and band.job.id == job.id
                else max(
                    (
                        item
                        for item in completed_energy_barrier_neb_candidates(document)
                        if item.job.id == job.id
                    ),
                    key=lambda item: as_aware_utc(item.result.created_at),
                    default=None,
                )
            )
            if own_band is not None:
                band_key = own_band.key
            else:
                # Completed without a band to read: as good as a run that did not finish.
                disposition = OwnerDisposition.ENDED
        return EnergyBarrierNebLine(
            key=key,
            disposition=disposition,
            job_id=job.id,
            job_state=job.status,
            status=job_status_word(job),
            definition_id=candidate_definition.id,
            in_active_definition=candidate_definition is definition,
            band_key=band_key,
        )
    if band is not None:
        return EnergyBarrierNebLine(
            key=key,
            disposition=OwnerDisposition.USABLE,
            job_id=band.job.id,
            job_state=band.job.status,
            status=job_status_word(band.job),
            band_key=band.key,
        )
    if stale_reason:
        return EnergyBarrierNebLine(key, OwnerDisposition.INELIGIBLE, reason=stale_reason)
    return EnergyBarrierNebLine(key, OwnerDisposition.MISSING)


@dataclass(frozen=True, slots=True)
class HopRowState:
    """A hop's status word in the Hops table and on the step card, and what it allows.

    ``status`` is the NEB job's status word, or :data:`INVALID_HOP_STATUS`,
    ``stale endpoint`` or ``stale saddle`` when the hop cannot run as it stands (never while its job is
    active, so the job keeps its status and its Cancel). ``stale`` and
    ``saddle_stale`` say which.
    """

    status: str
    stale: bool = False
    saddle_stale: bool = False

    @property
    def can_change_saddle(self) -> bool:
        """Whether the hop's saddle link or NEB seed can change: not stale, NEB not active."""

        return not self.stale and self.status.strip().lower() not in ACTIVE_JOB_STATUS_WORDS


def energy_barrier_hop_row_state(
    base_status: str,
    *,
    endpoint_stale_reason: str = "",
    saddle_stale_reason: str = "",
    has_band: bool = False,
) -> HopRowState:
    """The one rule for a hop's status: its job's ``base_status`` unless the hop went stale.

    A hop Add hops found is not a hop under the symmetry reads
    :data:`INVALID_HOP_STATUS`; an endpoint gone stale reads ``stale endpoint``; a
    linked saddle gone stale
    reads ``stale saddle`` while the hop has no band. A queued or running job
    keeps its own status whatever went stale under it.
    """

    status = base_status or "ready"
    job_active = status.strip().lower() in ACTIVE_JOB_STATUS_WORDS
    if job_active:
        return HopRowState(status)
    if endpoint_stale_reason:
        # Add hops flagged the hop itself: its endpoints are as they were.
        if invalid_hop_explanation(endpoint_stale_reason):
            return HopRowState(INVALID_HOP_STATUS, stale=True)
        return HopRowState("stale endpoint", stale=True)
    if saddle_stale_reason and not has_band:
        return HopRowState("stale saddle", saddle_stale=True)
    return HopRowState(status)


def energy_barrier_row_farms(
    definition: CalculationDefinition | None, key: str
) -> tuple[int, bool]:
    """Return hop ``key``'s CASTEP task-farm count and whether its row is configured.

    A row is configured once it stores a parameter, an advanced name or more
    than one farm.
    """

    entry = row_settings_entry(definition, key)
    params = entry.get("parameter_values", entry.get("params", {}))
    advanced = entry.get("added_advanced", [])
    farms = num_farms_from_extras(entry)
    configured = (
        (isinstance(params, Mapping) and bool(params))
        or (isinstance(advanced, list) and any(isinstance(name, str) for name in advanced))
        or farms > 1
    )
    return farms, configured


def band_has_strict_interior_peak(images: Sequence[TransitionStateImage] | None) -> bool:
    """Whether a finished band's highest image is strictly inside it, so it can be saved."""

    if images is None:
        return False
    try:
        strict_interior_neb_peak(images)
    except ValueError:
        return False
    return True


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

    What each owner says, by its own query: the linked saddle's relaxation
    (``saddle_relaxation``, from Muon Sites) and muon Hessian
    (``saddle_hessian``), the initial and final endpoints' muon Hessians
    (``initial_hessian``, ``final_hessian``; ``final_hessian`` is ``None`` for
    a hop between two images of one site, whose one line is
    ``initial_hessian``), all from Quantum Corrections, and the hop's NEB band
    (``neb_line``, across every NEB definition). ``neb_job_id``,
    ``neb_job_id``, ``neb_job_state`` and ``neb_job_status`` are the job the
    hop's row follows (the active definition's, else the band's);
    ``band_job_id`` is the job of the band ``band_key`` and ``neb`` show.
    ``row_state`` is the hop's status word and what it allows, by the rule the
    Hops table uses; ``farms`` and ``configured`` its row's task farms and
    whether it stores settings; ``can_promote_peak`` whether its band's
    highest image is strictly inside it; ``saddle_actions`` what the linked
    transition state allows (``None`` without one).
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
    neb_line: EnergyBarrierNebLine | None = None
    band_job_id: UUID | None = None
    initial_hessian: MuonHessianLine | None = None
    final_hessian: MuonHessianLine | None = None
    row_state: HopRowState = HopRowState("ready")
    farms: int = 1
    configured: bool = False
    can_promote_peak: bool = False
    saddle_actions: SavedTransitionStateActions | None = None
    #: Why Add hops found the hop is not a hop under the symmetry, as a sentence on
    #: the hop alone (:func:`invalid_hop_explanation`), whether or not it has a job or
    #: a band; ``""`` for a hop Add hops did not flag.
    invalid_reason: str = ""

    @property
    def is_stale(self) -> bool:
        return bool(self.stale_reason)

    @property
    def saddle_relaxation(self) -> SiteRelaxationLine | None:
        """Where Muon Sites stands on relaxing the linked transition state."""

        return self.saddle.relaxation if self.saddle is not None else None

    @property
    def saddle_hessian(self) -> MuonHessianLine | None:
        """Where Quantum Corrections stands on the linked transition state's muon Hessian."""

        return self.saddle.hessian_line if self.saddle is not None else None

    @property
    def same_site_endpoints(self) -> bool:
        """Whether both endpoints are images of one site, so they share one Hessian line."""

        return self.initial_hessian is not None and self.final_hessian is None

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

    band_data: Mapping[str, object] = (
        band.result.data if band is not None and isinstance(band.result.data, Mapping) else {}
    )

    if candidate is not None:
        name = energy_barrier_hop_names(document, candidates)[key]
        length_ang: float | None = candidate.path.length_ang
        charge_state = charge_state_for_job(candidate.reactant.job)
        initial_run_id: UUID | None = candidate.reactant.run.id
        final_run_id: UUID | None = candidate.product.run.id
        # The hop's row reads the active definition's job, else its finished band's:
        # its status, and the run, cancel and seed rules, follow that job.
        job = job_for_mapping_key(
            document, definition, key, calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE
        )
        neb_job = job if job is not None else (band.job if band is not None else None)
        neb_line = energy_barrier_neb_line(
            document, key, definition=definition, definitions=definitions, band=band
        )
        stale_reason = energy_barrier_hop_stale_reason(
            document,
            raw_source or {"key": key},
            definition=definition,
            definitions=definitions,
            bands=bands,
        )
        if stale_reason and neb_line.job_id is None:
            neb_line = replace(
                neb_line, disposition=OwnerDisposition.INELIGIBLE, reason=stale_reason
            )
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
        neb_line = energy_barrier_neb_line(
            document, key, definition=definition, definitions=definitions, band=band
        )
        path_key = (str(snapshot.get("key", "")).strip() if snapshot else "") or key
        # A band's hop held only by its NEB definition keeps the Add hops flag there.
        raw_source = raw_source or source or snapshot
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

    images = band_images(band.result) if band is not None else None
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

    relax_rows_by_job = muon_relaxation_rows_by_job(document)
    newest_phonons = newest_phonon_results(document)
    phonon_sources = {
        source.key: source
        for source in eligible_phonon_source_candidates(
            document, include_unrelaxed_transition_states=True
        )
    }
    saddle = (
        saved_transition_state_readout(
            document,
            live_record,
            relax_rows_by_job=relax_rows_by_job,
            newest_phonons=newest_phonons,
            candidates=phonon_sources,
        )
        if live_record is not None
        and live_record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        else None
    )
    saddle_actions = (
        saved_transition_state_actions(
            document,
            saddle,
            held_by_running_neb=saddle.site_id
            in transition_states_held_by_active_nebs(document, definitions, path_definitions),
        )
        if saddle is not None
        else None
    )
    initial_hessian: MuonHessianLine | None = None
    final_hessian: MuonHessianLine | None = None
    if candidate is not None:
        endpoint_keys = dict.fromkeys((candidate.reactant.key, candidate.product.key))
        endpoint_lines = [
            muon_hessian_line(
                document,
                endpoint_key,
                role="endpoint",
                newest_phonons=newest_phonons,
                relax_rows_by_job=relax_rows_by_job,
                candidates=phonon_sources,
            )
            for endpoint_key in endpoint_keys
        ]
        initial_hessian = endpoint_lines[0]
        final_hessian = endpoint_lines[1] if len(endpoint_lines) > 1 else None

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
                neb_images=images,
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

    invalid_reason = invalid_hop_explanation(str((raw_source or {}).get("stale_reason") or ""))
    farms, configured = energy_barrier_row_farms(definition, key)
    base_status = (
        job_status_word(neb_job)
        if candidate is None and neb_job is not None
        else row_status_word(neb_job)
    )
    row_state = energy_barrier_hop_row_state(
        base_status,
        endpoint_stale_reason=stale_reason,
        saddle_stale_reason=saddle_stale if candidate is not None else "",
        has_band=band is not None,
    )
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
        neb_line=neb_line,
        band_job_id=band.job.id if band is not None else None,
        initial_hessian=initial_hessian,
        final_hessian=final_hessian,
        row_state=row_state,
        farms=farms,
        configured=configured,
        can_promote_peak=band_has_strict_interior_peak(images),
        saddle_actions=saddle_actions,
        invalid_reason=invalid_reason,
    )


# --- catalogue matches of transition-state candidates -------------------------


@dataclass(frozen=True, slots=True)
class CatalogueSiteReadout:
    """What the project records of a catalogued site a transition-state candidate matches.

    ``name`` is the site's name in the Site catalogue and ``charge_state`` the
    charge state of the relaxation matched. ``is_transition_state`` is whether the
    catalogue holds it as a transition state. ``endpoint`` is ``"initial"``,
    ``"final"`` or ``"both"`` when the site is the hop's own initial or final site
    (both for a hop between images of one site), else ``""``. ``run_label`` names
    the relaxation's job and ``muon_constraint`` the constraint it held the muon
    by (``""``, ``"symmetry"`` or ``"fixed"``). ``hessian`` is where Quantum
    Corrections stands on the site's muon Hessian. ``relative_energy_eV`` is its
    total energy less the hop's initial site's, only when the two relaxations are
    comparable (:func:`~mufinder.services.source_candidates.compare_relaxation_comparability`).
    ``reclassify_refusal`` is why a stopping site cannot be reclassified as a
    transition state now (:func:`~mufinder.services.site_reclassification.site_reclassification_offer`),
    ``""`` when it can or the site is a transition state already;
    ``reclassify_stales_hop`` whether reclassifying it would take this hop stale (one
    of its own sites, while the hop has no NEB job).
    """

    key: str
    name: str
    charge_state: str | None
    is_transition_state: bool
    endpoint: Literal["", "initial", "final", "both"]
    run_label: str
    muon_constraint: Literal["", "symmetry", "fixed"]
    hessian: MuonHessianLine
    relative_energy_eV: float | None = None
    reclassify_refusal: str = ""
    reclassify_stales_hop: bool = False


@dataclass(frozen=True, slots=True)
class CatalogueMatchedCandidates:
    """A hop's transition-state candidates with their catalogue matches.

    ``candidates`` are the discovery's, in its order, each with its
    ``catalogue_matches``; ``sites`` reads every site matched, by key.
    """

    candidates: tuple[TransitionStateCandidate, ...]
    sites: Mapping[str, CatalogueSiteReadout]


def transition_state_catalogue_matches(
    document: ProjectDocument,
    hop: EnergyBarrierSourceCandidate,
    discovery: TransitionStateDiscovery,
    *,
    output_directory: Callable[[Job], Path | None] | None = None,
    geometry_cache: MutableMapping[Hashable, tuple[Hashable, tuple[TransitionStateCandidate, ...]]]
    | None = None,
    cache_key: Hashable = None,
) -> CatalogueMatchedCandidates:
    """Match ``hop``'s transition-state candidates against the Site catalogue.

    The catalogue is every relaxed site the Site catalogue lists (live stopping-site
    and relaxed transition-state records, by their representative relaxation, and
    the hop's own sites) relaxed from the host in the hop's charge state; a candidate
    matches one when the site's muon or an image of it under the hop's operations
    lies within
    :data:`~mufinder.science.energy_barriers.SITE_IMAGE_MATCH_TOLERANCE_ANG`
    (:func:`~mufinder.science.energy_barriers.catalogue_site_matches`). First, every
    such position the hop's symmetry swaps the sites at, inside discovery's corridor,
    is listed as a candidate of its own or added as a method to the candidate already
    there (:func:`~mufinder.science.energy_barriers.catalogue_site_candidates`). A match with
    the hop's own initial or final site is a ``symmetry_copy`` unless the candidate
    is at the hop's own end, whichever image of the site that is. A match records a
    position only: nothing about a barrier follows from it, and nothing is changed.
    Only reads.

    ``geometry_cache``, keyed by ``cache_key`` (which names ``discovery``), keeps the
    annotated candidates for the catalogue's current sites and relaxations, so the
    same candidate objects come back while it is unchanged; the readouts are read
    afresh each call.
    """

    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    if host is None or not discovery.candidates:
        return CatalogueMatchedCandidates(discovery.candidates, {})
    charge_state = charge_state_for_job(hop.reactant.job)
    # The sites the Site catalogue shows: a grouped relaxation only through its
    # record's representative, so one site is never counted or named twice.
    records = stopping_sites_by_key(document)
    listed = {key for key, record in records.items() if not record.stale_reason}
    listed.update((hop.reactant.key, hop.product.key))
    catalogue = [
        candidate
        for candidate in eligible_quantum_source_candidates(document)
        if candidate.key in listed
        and candidate.structure.parent_structure_id == host.id
        and charge_state_for_job(candidate.job) == charge_state
    ]
    catalogue_signature = tuple(
        (candidate.key, candidate.structure.id, candidate.run.id) for candidate in catalogue
    )
    cached = geometry_cache.get(cache_key) if geometry_cache is not None else None
    if cached is not None and cached[0] == catalogue_signature:
        annotated = cached[1]
    else:
        annotated = _catalogue_annotated_candidates(host, hop, discovery, catalogue)
        if geometry_cache is not None and cache_key is not None:
            # Only the catalogue as it stands now is kept for a discovery.
            geometry_cache[cache_key] = (catalogue_signature, annotated)
    matched_keys = {match.key for candidate in annotated for match in candidate.catalogue_matches}
    return CatalogueMatchedCandidates(
        annotated,
        _catalogue_site_readouts(
            document,
            hop,
            [candidate for candidate in catalogue if candidate.key in matched_keys],
            output_directory=output_directory,
        ),
    )


def _catalogue_annotated_candidates(
    host: Structure,
    hop: EnergyBarrierSourceCandidate,
    discovery: TransitionStateDiscovery,
    catalogue: Sequence[QuantumSourceCandidate],
) -> tuple[TransitionStateCandidate, ...]:
    """The hop's candidates with the catalogue's swap-element sites added, then matched."""

    pairs = [(candidate.key, candidate.structure) for candidate in catalogue]
    try:
        candidates = catalogue_site_candidates(
            discovery,
            pristine_structure=host,
            cell_structure=hop.reactant.structure,
            catalogue=pairs,
        )
        matches = catalogue_site_matches(
            pristine_structure=host,
            cell_structure=hop.reactant.structure,
            positions=[candidate.fractional_position for candidate in candidates],
            catalogue=pairs,
            operations=discovery.operations,
        )
    except ValueError:  # EnergyBarrierError, or a malformed cell
        return discovery.candidates
    lattice = np.asarray(hop.reactant.structure.lattice_vectors, dtype=float)
    annotated: list[TransitionStateCandidate] = []
    for candidate, found in zip(candidates, matches, strict=True):
        if not found:
            annotated.append(candidate)
            continue
        # The hop's ends as discovery unwrapped them, as the candidate carries them.
        ends: dict[str, list[Sequence[float]]] = {}
        ends.setdefault(hop.reactant.key, []).append(candidate.start_fractional)
        ends.setdefault(hop.product.key, []).append(candidate.end_fractional)
        relabelled = []
        for match in found:
            if match.key in ends:
                # At the hop's own end, not a periodic copy of it: compared unwrapped,
                # and then the distance is to that end.
                to_end = min(
                    float(
                        np.linalg.norm(
                            (
                                np.asarray(candidate.unwrapped_fractional_position, dtype=float)
                                - np.asarray(end, dtype=float)
                            )
                            @ lattice
                        )
                    )
                    for end in ends[match.key]
                )
                at_end = to_end <= SITE_IMAGE_MATCH_TOLERANCE_ANG
                match = replace(
                    match,
                    symmetry_copy=not at_end,
                    distance_ang=to_end if at_end else match.distance_ang,
                )
            relabelled.append(match)
        relabelled.sort(key=lambda match: match.distance_ang)
        annotated.append(replace(candidate, catalogue_matches=tuple(relabelled)))
    return tuple(annotated)


def _catalogue_site_readouts(
    document: ProjectDocument,
    hop: EnergyBarrierSourceCandidate,
    sites: Sequence[QuantumSourceCandidate],
    *,
    output_directory: Callable[[Job], Path | None] | None,
) -> dict[str, CatalogueSiteReadout]:
    # Imported here: reclassification words hops with this module's names.
    from mufinder.services.site_reclassification import site_reclassification_offer

    if not sites:
        return {}
    names = site_record_names(document, sites)
    relax_rows_by_job = muon_relaxation_rows_by_job(document)
    newest_phonons = newest_phonon_results(document)
    phonon_sources = {
        source.key: source
        for source in eligible_phonon_source_candidates(
            document, include_unrelaxed_transition_states=True
        )
    }
    initial = hop.reactant
    records = stopping_sites_by_key(document)
    input_owners = (
        JobInputOwners(document, output_directory) if output_directory is not None else None
    )
    readouts: dict[str, CatalogueSiteReadout] = {}
    for site in sites:
        is_transition_state = phonon_source_is_transition_state(site)
        refusal = ""
        stales_hop = False
        if not is_transition_state:
            record = records.get(site.key)
            offer = site_reclassification_offer(document, record.id if record else None)
            if not offer.enabled:
                refusal = offer.tooltip or "This site is not listed in the Site catalogue."
            elif offer.preview is not None and hop.key in offer.preview.endpoint_hop_keys:
                # The hop's own site: it goes stale unless the hop keeps its status.
                definition, definitions = energy_barrier_neb_definitions(document)
                stales_hop = not energy_barrier_hop_keeps_status(
                    document, hop.key, definition=definition, definitions=definitions
                )
        endpoint: Literal["", "initial", "final", "both"] = ""
        if site.key == initial.key and site.key == hop.product.key:
            endpoint = "both"
        elif site.key == initial.key:
            endpoint = "initial"
        elif site.key == hop.product.key:
            endpoint = "final"
        _force, _tol, constraint = recorded_relaxation_muon_force(document, site, relax_rows_by_job)
        relative: float | None = None
        if (
            site.key != initial.key
            # The initial site's energy must be its hop's own run's.
            and _endpoint_energy_run_id(document, initial) == initial.run.id
            and site.total_energy_eV is not None
            and initial.total_energy_eV is not None
            and math.isfinite(float(site.total_energy_eV))
            and math.isfinite(float(initial.total_energy_eV))
            and compare_relaxation_comparability(
                document,
                (initial, site),
                output_directory=output_directory,
                input_owners=input_owners,
            ).comparable
        ):
            relative = float(site.total_energy_eV) - float(initial.total_energy_eV)
        readouts[site.key] = CatalogueSiteReadout(
            key=site.key,
            name=names.get(site.key, site.site.label),
            charge_state=charge_state_for_job(site.job),
            is_transition_state=is_transition_state,
            endpoint=endpoint,
            run_label=site.job.label,
            muon_constraint=constraint,
            hessian=muon_hessian_line(
                document,
                site.key,
                role="saddle" if is_transition_state else "endpoint",
                newest_phonons=newest_phonons,
                relax_rows_by_job=relax_rows_by_job,
                candidates=phonon_sources,
            ),
            relative_energy_eV=relative,
            reclassify_refusal=refusal,
            reclassify_stales_hop=stales_hop,
        )
    return readouts


__all__ = [
    "AUTO_IDPP_SEEDING_MODE",
    "CatalogueMatchedCandidates",
    "CatalogueSiteReadout",
    "INVALID_HOP_STATUS",
    "NEB_SEED_PROVENANCE_MAPPING",
    "SADDLE_LINK_FIELDS",
    "TRANSITION_STATE_SEEDING_MODES",
    "EnergyBarrierHopProjection",
    "EnergyBarrierNebLine",
    "HopBarrierEnergies",
    "HopRowState",
    "HopSaddles",
    "HopSaddleLink",
    "HopSubmittedSeed",
    "SavedTransitionStateActions",
    "SavedTransitionStateReadout",
    "band_has_strict_interior_peak",
    "completed_energy_barrier_bands_by_key",
    "endpoint_rerun_reasons",
    "energy_barrier_band_hop_name",
    "energy_barrier_band_saddle",
    "energy_barrier_band_seed_provenance",
    "energy_barrier_hop_keeps_status",
    "energy_barrier_hop_projection",
    "energy_barrier_hop_row_state",
    "energy_barrier_hop_stale_reason",
    "energy_barrier_job_seed_provenance",
    "energy_barrier_neb_definitions",
    "energy_barrier_neb_line",
    "energy_barrier_path_charge_state",
    "energy_barrier_row_farms",
    "energy_barrier_saddle_link_fields",
    "hops_linking_transition_state",
    "hops_through_site",
    "resolve_energy_barrier_saddle_link",
    "saved_transition_state_actions",
    "saved_transition_state_readout",
    "transition_state_catalogue_matches",
    "transition_states_held_by_active_nebs",
]
