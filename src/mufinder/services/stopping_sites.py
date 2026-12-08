"""The project's distinct muon stopping sites, kept as durable records.

A distinct site is a :class:`~mufinder.domain.models.StoppingSite`, stored in
``document.stopping_sites`` (persisted under ``entities/stopping_sites/<id>.json``).
Every cluster of every relaxation analysis workspace that holds a grouping has
one record (origin ``cluster``), and every eligible relaxed site
(:func:`~mufinder.services.source_candidates.eligible_quantum_source_candidates`)
whose relaxation no grouped workspace includes has one of its own (origin
``single_relaxation``). The records of the analysis pinned to the Muon Sites
summary for a charge state carry ``pinned``; the summary cards read them.

:func:`reconcile_stopping_sites` is the one code path that builds and updates
the records. It is idempotent: run again on its own output it changes nothing.
It runs when a project loads, after the workspaces are stored (a grouping
applied or cleared, relaxations added or removed, a workspace deleted), when a
pin is stored or removed, and when a muon relaxation completes, is reset or is
removed. A record follows its cluster across regrouping: it is matched first by
its representative relaxation job, then by the nearest-image distance of its
position within the grouping's tolerance, so its id, its custom name and its
notes survive. A record nothing matches is removed, unless a downstream row
uses its ``source_key`` (:func:`site_usage`) and no live record carries that
key; it then stays, marked stale with the reason. A record that follows its
cluster to a new representative takes that representative's key; a row that
still uses the old key keeps a stale record of it.

Downstream rows keep the source keys they store: a record carries its
representative relaxation's key (``source_key``), and "used in" is found by
matching it, or for a magnetic-field site or a diffusion path by the
representative relaxation job.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import numpy as np

from mufinder.domain.charge_states import (
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    CalculationDefinition,
    CalculationRun,
    Job,
    RelaxationAnalysisWorkspace,
    Result,
    StoppingSite,
    utc_now,
)
from mufinder.domain.routes import magnetic_field_workspace_route
from mufinder.domain.text import plural
from mufinder.persistence.codec import to_jsonable, uuid_or_none
from mufinder.persistence.migrations import SUMMARY_PIN_KEYS
from mufinder.persistence.project_codec import stopping_site_from_dict
from mufinder.science.lattice import nearest_image_distance
from mufinder.services.analysis_grouping import grouping_settings
from mufinder.services.job_paths import (
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
    folder_seed_owners,
    job_seed_name,
    normalized_dir_key,
)
from mufinder.services.job_results import extract_total_energy
from mufinder.services.muon_sites_summary import (
    SUMMARY_CHARGE_STATES,
    grouping_method_text,
    muon_sites_summary_snapshots,
    ranked_distinct_sites,
    relaxed_site_grouping,
    relaxed_site_name,
)
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    definitions_for_stage,
)
from mufinder.services.project_summary import muon_relaxation_row_jobs
from mufinder.services.source_candidates import (
    CompletedRelaxationAnalysisSource,
    QuantumSourceCandidate,
    charge_state_for_job,
    charge_state_label_for_job,
    completed_muon_relaxation_sources,
    eligible_quantum_source_candidates,
    energy_barrier_generated_sources,
    job_row_key,
    muon_relaxation_rows_by_job,
    newest_results_for_calc_type,
    quantum_source_relative_energies,
    relaxed_site_job_keys,
    relaxed_site_row_keys,
    result_row_key,
    source_relaxation_parameter_values,
)
from mufinder.services.zpe_ranking import phonon_job_for_row
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE, HYPERFINE_SET_CALC_TYPE
from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

if TYPE_CHECKING:
    from mufinder.services.project_survey import SurveyLayer

LOGGER = logging.getLogger(__name__)

#: Why a cluster's record is stale while its cluster is still in the grouping.
STALE_REPRESENTATIVE_REASON = "Its representative relaxation was started again or removed."
#: Why a kept record is stale once its analysis is gone.
STALE_ANALYSIS_DELETED_REASON = "Its analysis was deleted."
#: Why a kept record is stale once its analysis's grouping was cleared while its
#: relaxation remains; a relaxation gone or started again reads
#: :data:`STALE_RELAXATION_REASON` instead.
STALE_GROUPING_CLEARED_REASON = "Its analysis's grouping was cleared."
#: Why a kept record is stale once its analysis was regrouped without it.
STALE_REGROUPED_REASON = "Its analysis was regrouped without it."
#: Why a kept single-relaxation record is stale once its relaxation joined a grouping.
STALE_GROUPED_REASON = "Its relaxation was grouped in an analysis."
#: Why a kept record is stale once its relaxation is no longer eligible: a single
#: relaxation's, or a cluster's representative once its grouping was cleared.
STALE_RELAXATION_REASON = "Its relaxation was started again or removed."

#: The reasons of a record kept only because a downstream row uses it.
_ORPHAN_REASONS = frozenset(
    {
        STALE_ANALYSIS_DELETED_REASON,
        STALE_GROUPING_CLEARED_REASON,
        STALE_REGROUPED_REASON,
        STALE_GROUPED_REASON,
        STALE_RELAXATION_REASON,
    }
)

#: Position-matching tolerance, in ångström, when a grouping records none or an invalid one.
_DEFAULT_MATCH_TOLERANCE_ANG = 0.25


class SiteUseKind(StrEnum):
    """The downstream workflows a stopping site can be used in."""

    HYPERFINE_COUPLING = "hyperfine_coupling"
    QUANTUM_CORRECTIONS = "quantum_corrections"
    ENERGY_BARRIERS = "energy_barriers"
    MAGNETIC_FIELDS = "magnetic_fields"


@dataclass(frozen=True, slots=True)
class SiteUse:
    """One downstream row that starts from a stopping site.

    ``owner`` identifies the row's holder: a definition id for Hyperfine
    Coupling and Quantum Corrections, a path key for Energy Barriers, and the
    page or workspace id for Magnetic Fields. ``label`` is its name there.
    ``route`` is the navigator route of the page that shows the row and
    ``row_key`` the key of its row on that page (the source key, or the path
    key), ``""`` for a Magnetic Fields page or workspace, which has no rows.
    """

    kind: SiteUseKind
    owner: str
    label: str
    route: str = ""
    row_key: str = ""


def default_cluster_site_name(wyckoff_label: str, rank: int) -> str:
    """Return a cluster record's default name: ``"8g · site 1"`` or ``"Site 1"``."""

    return f"{wyckoff_label} · site {rank}" if wyckoff_label else f"Site {rank}"


# --- reading -----------------------------------------------------------------


def _site_order(document: ProjectDocument) -> dict[UUID, int]:
    ordered = sorted(
        document.analysis_workspaces.values(),
        key=lambda workspace: (workspace.position, workspace.created_at, str(workspace.id)),
    )
    return {workspace.id: index for index, workspace in enumerate(ordered)}


def _sorted_records(
    document: ProjectDocument, records: Iterable[StoppingSite]
) -> list[StoppingSite]:
    order = _site_order(document)
    charge_order = {state: index for index, state in enumerate(SUMMARY_CHARGE_STATES)}

    def key(record: StoppingSite) -> tuple[object, ...]:
        cluster = record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
        return (
            charge_order.get(record.charge_state, len(charge_order)),
            record.charge_state,
            0 if cluster else 1,
            order.get(record.workspace_id, len(order)) if record.workspace_id else 0,
            record.rank,
            str(record.id),
        )

    return sorted(records, key=key)


def stopping_sites(
    document: ProjectDocument | None, *, all_hosts: bool = False
) -> list[StoppingSite]:
    """Return the project's stopping sites on the active host, in a stable order.

    Charge state first (positive muon, then muonium), then the clustered sites
    of each analysis in tab and rank order, then the single relaxations by
    rank. A record that names no host counts as the active host's.
    ``all_hosts`` returns every host's records.
    """

    if document is None:
        return []
    host_id = document.project.host_structure_id
    records = [
        record
        for record in document.stopping_sites.values()
        if all_hosts or record.host_structure_id is None or record.host_structure_id == host_id
    ]
    return _sorted_records(document, records)


def stopping_site_by_key(document: ProjectDocument | None, key: str) -> StoppingSite | None:
    """Return the stopping site whose ``source_key`` is ``key``, else ``None``.

    Two analyses of the same relaxations give two records with one key; the
    pinned one is preferred, then a live one, then the first in
    :func:`stopping_sites` order.
    """

    if document is None or not str(key).strip():
        return None
    return stopping_sites_by_key(document).get(key)


def stopping_sites_by_key(document: ProjectDocument | None) -> dict[str, StoppingSite]:
    """Return :func:`stopping_site_by_key` of every source key a record carries, read once."""

    if document is None:
        return {}
    found: dict[str, StoppingSite] = {}
    for record in stopping_sites(document, all_hosts=True):
        if not record.source_key:
            continue
        held = found.get(record.source_key)
        if held is None or (not record.pinned, bool(record.stale_reason)) < (
            not held.pinned,
            bool(held.stale_reason),
        ):
            found[record.source_key] = record
    return found


def site_record_names(
    document: ProjectDocument | None, candidates: Sequence[QuantumSourceCandidate]
) -> dict[str, str]:
    """Return the name of each of ``candidates``' sites, by source key.

    The name of the stopping site that carries the candidate's key
    (:func:`stopping_site_by_key`): ``8g · site 1`` by default, or the name
    given in the Site catalogue. A candidate with no record yet is named by
    :func:`~mufinder.services.muon_sites_summary.relaxed_site_name`.
    """

    records = stopping_sites_by_key(document)
    return {
        candidate.key: (
            record.name
            if (record := records.get(candidate.key)) is not None and record.name.strip()
            else relaxed_site_name(candidate)
        )
        for candidate in candidates
    }


def pinned_stopping_sites(
    document: ProjectDocument | None, charge_state: str, workspace_id: object
) -> list[StoppingSite]:
    """Return the pinned records of ``workspace_id`` in ``charge_state``, in rank order."""

    if document is None:
        return []
    target = uuid_or_none(workspace_id)
    if target is None:
        return []
    records = [
        record
        for record in document.stopping_sites.values()
        if record.pinned and record.workspace_id == target and record.charge_state == charge_state
    ]
    return sorted(records, key=lambda record: (record.rank, str(record.id)))


def pinned_sites_state(document: ProjectDocument | None) -> object:
    """Return a comparable value that changes whenever the summary's pinned sites do."""

    if document is None:
        return None
    return (
        to_jsonable(document.project.muon_sites_summary),
        sorted(
            (to_jsonable(record) for record in document.stopping_sites.values() if record.pinned),
            key=lambda payload: str(payload["id"]),
        ),
    )


def stopping_sites_state(document: ProjectDocument | None) -> object:
    """Return a comparable value that changes whenever any site record does, notes aside.

    The Site catalogue compares it to notice sites that a completing, reset or
    removed relaxation changed while it is open; notes are typed in the
    catalogue itself, so they are left out.
    """

    if document is None:
        return None
    payloads = []
    for record in document.stopping_sites.values():
        payload = to_jsonable(record)
        payload.pop("notes", None)
        payloads.append(payload)
    return sorted(payloads, key=lambda payload: str(payload["id"]))


def rename_stopping_site(document: ProjectDocument | None, site_id: UUID, name: str) -> bool:
    """Give a stopping site a custom name; a blank name restores the default.

    Returns whether the record changed.
    """

    record = document.stopping_sites.get(site_id) if document is not None else None
    if record is None or document is None:
        return False
    cleaned = str(name).strip()
    before = (record.name, record.name_is_custom)
    if cleaned:
        record.name = cleaned
        record.name_is_custom = True
    else:
        record.name_is_custom = False
        reconcile_stopping_sites(document)
    return (record.name, record.name_is_custom) != before


def set_site_notes(document: ProjectDocument | None, site_id: UUID, notes: str) -> bool:
    """Store free-text notes on a stopping site; returns whether they changed."""

    record = document.stopping_sites.get(site_id) if document is not None else None
    if record is None:
        return False
    text = str(notes)
    if record.notes == text:
        return False
    record.notes = text
    return True


# --- usage -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _UsageIndex:
    """Which source keys and relaxation jobs downstream rows start from."""

    source_keys: frozenset[str]
    job_ids: frozenset[UUID]

    def uses(self, record: StoppingSite) -> bool:
        return (bool(record.source_key) and record.source_key in self.source_keys) or (
            record.representative_job_id is not None
            and record.representative_job_id in self.job_ids
        )


_SOURCE_KEYED_STAGES = {
    WorkflowStage.HYPERFINE_COUPLING: SiteUseKind.HYPERFINE_COUPLING,
    WorkflowStage.QUANTUM_CORRECTIONS: SiteUseKind.QUANTUM_CORRECTIONS,
}


def _downstream_uses(document: ProjectDocument) -> list[tuple[SiteUse, str, frozenset[UUID]]]:
    """Return every downstream row with the source key and the jobs it starts from."""

    uses: list[tuple[SiteUse, str, frozenset[UUID]]] = []
    active_by_kind = {
        SiteUseKind.HYPERFINE_COUPLING: active_definition(
            document,
            WorkflowStage.HYPERFINE_COUPLING,
            calc_type=HYPERFINE_SET_CALC_TYPE,
        ),
        SiteUseKind.QUANTUM_CORRECTIONS: active_definition(
            document,
            WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        ),
    }
    eligible_keys: set[str] | None = None
    results_by_kind: dict[SiteUseKind, Mapping[UUID, Result]] = {}
    for definition in document.calculations.values():
        kind = _SOURCE_KEYED_STAGES.get(definition.workflow_stage)  # type: ignore[arg-type]
        if kind is None:
            continue
        labels = _stored_source_labels(definition)
        with_job = relaxed_site_job_keys(document, definition)
        # The page's rows: the sites chosen for it and those it has a job for.
        for key in relaxed_site_row_keys(document, definition):
            row_key = key
            if eligible_keys is None:
                eligible_keys = {
                    candidate.key for candidate in eligible_quantum_source_candidates(document)
                }
            if definition is not active_by_kind[kind] or (
                key not in eligible_keys and key in with_job
            ):
                by_job = results_by_kind.get(kind)
                if by_job is None:
                    by_job = _newest_results_by_job_for_kind(document, kind)
                    results_by_kind[kind] = by_job
                row_key = (
                    _result_row_key_for_definition(
                        document,
                        kind,
                        definition,
                        key,
                        by_job,
                        ineligible=key not in eligible_keys,
                    )
                    or key
                )
            use = SiteUse(kind, str(definition.id), labels.get(key) or key, kind.value, row_key)
            uses.append((use, key, frozenset()))
    for source in energy_barrier_generated_sources(document):
        jobs = frozenset(
            job_id
            for job_id in (
                uuid_or_none(source.get("reactant_job_id")),
                uuid_or_none(source.get("product_job_id")),
            )
            if job_id is not None
        )
        if jobs:
            key = str(source.get("key", "")).strip()
            label = str(source.get("label", "")).strip() or key
            kind = SiteUseKind.ENERGY_BARRIERS
            uses.append((SiteUse(kind, key, label, kind.value, key), "", jobs))
    for owner, label, form in _magnetic_field_forms(document):
        site = form.get("selected_muon_site")
        properties = site.get("properties") if isinstance(site, Mapping) else None
        jobs = frozenset(_field_site_job_ids(properties))
        if jobs:
            # The page's owner is its route; a saved workspace has a route of its own.
            route = (
                MAGNETIC_FIELDS_ROUTE
                if owner == MAGNETIC_FIELDS_ROUTE
                else magnetic_field_workspace_route(owner)
            )
            use = SiteUse(SiteUseKind.MAGNETIC_FIELDS, owner, label, route)
            uses.append((use, "", jobs))
    return uses


def _newest_results_by_job_for_kind(
    document: ProjectDocument, kind: SiteUseKind
) -> Mapping[UUID, Result]:
    if kind is SiteUseKind.QUANTUM_CORRECTIONS:
        by_job, _standalone = newest_results_for_calc_type(
            document, QUANTUM_PHONON_CALC_TYPE, require_mapping_data=True
        )
        return by_job
    by_job, _standalone = newest_results_for_calc_type(document, HYPERFINE_CALC_TYPE)
    return by_job


def _result_row_key_for_definition(
    document: ProjectDocument,
    kind: SiteUseKind,
    definition: CalculationDefinition,
    key: str,
    by_job: Mapping[UUID, Result],
    *,
    ineligible: bool = False,
) -> str:
    if kind is SiteUseKind.QUANTUM_CORRECTIONS:
        job = phonon_job_for_row(document, definition, key)
        if job is not None:
            if job.status == JobStatus.COMPLETED:
                result = by_job.get(job.id)
                if result is not None:
                    return result_row_key(result.id)
            if ineligible:
                return job_row_key(job.id)
            return ""
        if ineligible:
            sp_mapping = definition.parameters.get(QUANTUM_SINGLEPOINT_JOB_MAPPING)
            sp_id = uuid_or_none(sp_mapping.get(key)) if isinstance(sp_mapping, Mapping) else None
            if sp_id is not None and sp_id in document.jobs:
                return job_row_key(sp_id)
        return ""
    mapping = definition.parameters.get("job_ids_by_label")
    job_id = uuid_or_none(mapping.get(key)) if isinstance(mapping, Mapping) else None
    job = document.jobs.get(job_id) if job_id is not None else None
    if job is None or job.status != JobStatus.COMPLETED:
        return ""
    result = by_job.get(job.id)
    return result_row_key(result.id) if result is not None else ""


def _magnetic_field_forms(
    document: ProjectDocument,
) -> list[tuple[str, str, Mapping[str, object]]]:
    # Deferred: ``magnetic_field_results`` reaches this module through the summary.
    from mufinder.services.magnetic_field_results import magnetic_field_owner_forms

    return [
        (owner, name, form)
        for owner, name, form in magnetic_field_owner_forms(document)
        if owner and form is not None
    ]


def _field_site_job_ids(properties: object) -> tuple[UUID, ...]:
    # Deferred: ``magnetic_field_sites`` imports the analysis workspaces, which import this module.
    from mufinder.services.magnetic_field_sites import site_source_job_ids

    return site_source_job_ids(properties if isinstance(properties, Mapping) else None)


def _usage_index(
    document: ProjectDocument,
    without: tuple[UUID, Collection[str]] | None = None,
    *,
    without_pairs: Collection[tuple[UUID, str]] = (),
) -> _UsageIndex:
    """Index the downstream uses; ``without`` or ``without_pairs`` leaves out rows being dropped."""

    excluded = {(str(def_id), key) for def_id, key in without_pairs}
    keys: set[str] = set()
    job_ids: set[UUID] = set()
    for use, key, jobs in _downstream_uses(document):
        if without is not None and use.owner == str(without[0]) and key in without[1]:
            continue
        if excluded and (use.owner, key) in excluded:
            continue
        if key:
            keys.add(key)
        job_ids |= jobs
    return _UsageIndex(frozenset(keys), frozenset(job_ids))


def _kept_record_stays(record: StoppingSite, usage: _UsageIndex) -> bool:
    """Whether a record no grouping or relaxation backs stays: while a downstream row uses it."""

    return usage.uses(record)


def keys_leaving_catalogue_for_rows(
    document: ProjectDocument | None,
    dropped: Collection[tuple[UUID, str]],
) -> set[str]:
    """Return those source keys in ``dropped`` whose stale site leaves the Site catalogue.

    Evaluates the full batch of ``(definition_id, source_key)`` pairs removed
    together so a stale site whose last remaining uses span more than one
    definition is still detected as leaving.
    """

    if document is None or not dropped:
        return set()
    wanted = {key for _def_id, key in dropped if key}
    if not wanted:
        return set()
    kept = [
        record
        for record in document.stopping_sites.values()
        if record.source_key in wanted and record.stale_reason in _ORPHAN_REASONS
    ]
    if not kept:
        return set()
    backed = {
        record.source_key
        for record in document.stopping_sites.values()
        if record.source_key in wanted and record.stale_reason not in _ORPHAN_REASONS
    }
    usage = _usage_index(document, without_pairs=dropped)
    return {
        record.source_key
        for record in kept
        if record.source_key not in backed and not _kept_record_stays(record, usage)
    }


def keys_leaving_catalogue(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    keys: Collection[str],
) -> set[str]:
    """Return those of ``keys`` whose site leaves the Site catalogue once ``definition`` drops them.

    A site leaves when its record is kept only because a downstream row uses
    it (no grouping or relaxation backs it any more) and no row other than
    ``definition``'s rows of ``keys`` uses it: the next
    :func:`reconcile_stopping_sites` prunes it by the same rule. A site whose
    record a grouping or relaxation still backs stays, stale or not.
    """

    if document is None or definition is None or not keys:
        return set()
    return keys_leaving_catalogue_for_rows(document, [(definition.id, key) for key in keys])


def site_usage(document: ProjectDocument | None, site: StoppingSite) -> list[SiteUse]:
    """Return the downstream rows that start from ``site``.

    Hyperfine Coupling and Quantum Corrections rows match by ``source_key``;
    diffusion paths and magnetic-field sites, which store no source key, match
    by the representative relaxation job.
    """

    if document is None:
        return []
    found: list[SiteUse] = []
    for use, key, jobs in _downstream_uses(document):
        if (key and key == site.source_key) or (
            site.representative_job_id is not None and site.representative_job_id in jobs
        ):
            found.append(use)
    return found


# --- reconcile -----------------------------------------------------------------


@dataclass(slots=True)
class _Context:
    """What one reconcile reads from the document, each piece built once."""

    candidates_by_job: dict[UUID, QuantumSourceCandidate]
    candidates: list[QuantumSourceCandidate]
    completed: list[CompletedRelaxationAnalysisSource]
    completed_by_job: dict[UUID, CompletedRelaxationAnalysisSource]
    host_by_job: dict[UUID, UUID]


def _latest_runs(document: ProjectDocument) -> dict[UUID, CalculationRun]:
    latest: dict[UUID, CalculationRun] = {}
    for run in document.runs.values():
        if run.job_id is None:
            continue
        previous = latest.get(run.job_id)
        if previous is None or run.run_index > previous.run_index:
            latest[run.job_id] = run
    return latest


def _context(document: ProjectDocument) -> _Context:
    latest = _latest_runs(document)

    def total_energy(job_id: UUID) -> float | None:
        run = latest.get(job_id)
        result = (
            document.results.get(run.result_id)
            if run is not None and run.result_id is not None
            else None
        )
        return None if result is None else extract_total_energy(result.data)

    rows: list[tuple[str, str, UUID | None, Job | None]] = []
    host_by_job: dict[UUID, UUID] = {}
    for definition in definitions_for_stage(
        document,
        WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
    ):
        definition_rows = muon_relaxation_row_jobs(document, definition)
        rows.extend(definition_rows)
        host_id = definition.input_structure_ids[0] if definition.input_structure_ids else None
        if host_id is not None:
            for _label, _charge, _site, job in definition_rows:
                if job is not None:
                    host_by_job.setdefault(job.id, host_id)
    completed = completed_muon_relaxation_sources(
        document, rows, run_for_job=latest.get, total_energy_for_job=total_energy
    )
    candidates = eligible_quantum_source_candidates(document)
    return _Context(
        candidates_by_job={candidate.job.id: candidate for candidate in candidates},
        candidates=candidates,
        completed=completed,
        completed_by_job={source.job_id: source for source in completed},
        host_by_job=host_by_job,
    )


def _lattice(document: ProjectDocument, host_id: UUID | None) -> np.ndarray | None:
    host = document.structures.get(host_id) if host_id is not None else None
    if host is None or not host.lattice_vectors:
        return None
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    return lattice if lattice.shape == (3, 3) else None


def _match_tolerance_ang(clustering: Mapping[str, object]) -> float:
    settings = grouping_settings(clustering)
    if settings.get("method") == "connected":
        value = settings.get("connected_tolerance_ang")
    else:
        value = settings.get("wyckoff_match_tolerance_ang")
    try:
        tolerance = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return _DEFAULT_MATCH_TOLERANCE_ANG
    return tolerance if np.isfinite(tolerance) and tolerance >= 0 else _DEFAULT_MATCH_TOLERANCE_ANG


def _wyckoff_multiplicities(result: Mapping[str, object]) -> dict[int, int]:
    multiplicities: dict[int, int] = {}
    raw = result.get("wyckoff_assignments")
    for entry in raw if isinstance(raw, list) else ():
        if not isinstance(entry, Mapping):
            continue
        match = entry.get("match")
        try:
            cluster_index = int(entry.get("cluster_index", 0))
            multiplicity = int(match.get("multiplicity"))  # type: ignore[union-attr, arg-type]
        except (AttributeError, TypeError, ValueError):
            continue
        multiplicities[cluster_index] = multiplicity
    return multiplicities


def _clusters_by_index(result: Mapping[str, object]) -> dict[int, Mapping[str, object]]:
    clusters: dict[int, Mapping[str, object]] = {}
    raw = result.get("clusters")
    for cluster in raw if isinstance(raw, list) else ():
        if not isinstance(cluster, Mapping):
            continue
        try:
            clusters[int(cluster.get("cluster_index", 0))] = cluster
        except (TypeError, ValueError):
            continue
    return clusters


def _workspace_result(workspace: RelaxationAnalysisWorkspace) -> Mapping[str, object] | None:
    result = (
        workspace.clustering.get("result") if isinstance(workspace.clustering, Mapping) else None
    )
    clusters = result.get("clusters") if isinstance(result, Mapping) else None
    if not isinstance(result, Mapping) or not isinstance(clusters, list) or not clusters:
        return None
    return result


def _member_job_ids(
    workspace: RelaxationAnalysisWorkspace,
    result: Mapping[str, object],
    context: _Context,
) -> tuple[dict[int, list[UUID]], set[UUID]]:
    """Return each cluster's member relaxation jobs by cluster index, and the ungrouped jobs.

    A clustering result indexes the workspace's relaxed sites in energy order,
    the order :func:`completed_muon_relaxation_sources` gives, and stores no
    job ids for its members. The sites in today's order are taken as the
    grouped ones only while they still agree with the result: as many sites as
    labels, and every cluster's stored representative a member of that cluster
    at its stored ``representative_index``. Otherwise (a member was started
    again, removed or re-relaxed to another energy) each cluster lists its
    representative only. A relaxation added after the grouping was applied has
    label 0 and is ungrouped; when the labels cannot be trusted no job is
    reported ungrouped.
    """

    workspace_jobs = set(workspace.job_ids)
    ordered = [source.job_id for source in context.completed if source.job_id in workspace_jobs]
    labels = result.get("cluster_labels")
    clusters = _clusters_by_index(result)
    representatives_only: dict[int, list[UUID]] = {}
    for cluster_index, cluster in clusters.items():
        job_id = uuid_or_none(cluster.get("representative_job_id"))
        if job_id is not None:
            representatives_only[cluster_index] = [job_id]
    if not isinstance(labels, list) or len(labels) != len(ordered):
        return representatives_only, set()
    members: dict[int, list[UUID]] = {}
    ungrouped: set[UUID] = set()
    for job_id, label in zip(ordered, labels, strict=True):
        try:
            cluster_index = int(label)
        except (TypeError, ValueError):
            return representatives_only, set()
        if cluster_index > 0:
            members.setdefault(cluster_index, []).append(job_id)
        else:
            ungrouped.add(job_id)
    for cluster_index, cluster in clusters.items():
        job_id = uuid_or_none(cluster.get("representative_job_id"))
        try:
            index = int(cluster.get("representative_index"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            index = None
        if job_id is None:
            continue
        if job_id not in members.get(cluster_index, ()) or (
            index is not None and not (0 <= index < len(ordered) and ordered[index] == job_id)
        ):
            return representatives_only, set()
    return members, ungrouped


def _position_spread(
    position: Sequence[float],
    member_job_ids: Sequence[UUID],
    context: _Context,
    lattice: np.ndarray | None,
) -> float | None:
    if lattice is None:
        return None
    distances = [
        nearest_image_distance(source.folded_fractional_position, position, lattice)
        for source in (context.completed_by_job.get(job_id) for job_id in member_job_ids)
        if source is not None
    ]
    return max(distances) if distances else None


def _match_records(
    previous: Sequence[StoppingSite],
    clusters: Sequence[Mapping[str, object]],
    lattice: np.ndarray | None,
    tolerance: float,
) -> dict[int, StoppingSite]:
    """Pair each ranked cluster with a previous record of its workspace.

    By representative relaxation job first; then the remaining pairs nearest
    first, within ``tolerance`` (nearest-image distance in ångström), each
    record and cluster used once. A record of a current cluster is always
    preferred to one kept only because a downstream row uses it.
    """

    def orphan(record: StoppingSite) -> bool:
        return record.stale_reason in _ORPHAN_REASONS

    matched: dict[int, StoppingSite] = {}
    used: set[UUID] = set()
    # Orphans first, so a current record with the same job replaces them.
    by_job = {
        record.representative_job_id: record
        for record in sorted(previous, key=lambda item: not orphan(item))
        if record.representative_job_id is not None
    }
    for index, cluster in enumerate(clusters):
        record = by_job.get(uuid_or_none(cluster.get("representative_job_id")))
        if record is not None and record.id not in used:
            matched[index] = record
            used.add(record.id)
    if lattice is None:
        return matched
    pairs: list[tuple[float, int, int]] = []
    for index, cluster in enumerate(clusters):
        if index in matched:
            continue
        for record_index, record in enumerate(previous):
            if record.id in used:
                continue
            distance = nearest_image_distance(
                record.fractional_position,
                cluster["fractional_position"],  # type: ignore[arg-type]
                lattice,
            )
            if distance <= tolerance:
                pairs.append((orphan(record), distance, index, record_index))
    for _orphan, _distance, index, record_index in sorted(pairs):
        record = previous[record_index]
        if index in matched or record.id in used:
            continue
        matched[index] = record
        used.add(record.id)
    return matched


def _set(record: StoppingSite, **values: object) -> None:
    for name, value in values.items():
        setattr(record, name, value)


def _cluster_records(
    document: ProjectDocument,
    workspace: RelaxationAnalysisWorkspace,
    result: Mapping[str, object],
    previous: Sequence[StoppingSite],
    context: _Context,
) -> tuple[list[StoppingSite], set[UUID]]:
    """Return the records of ``workspace``'s clusters and its ungrouped relaxation jobs."""

    ranked = ranked_distinct_sites(result)
    if not ranked:
        return [], set()
    lattice = _lattice(document, workspace.host_structure_id)
    host = (
        document.structures.get(workspace.host_structure_id)
        if workspace.host_structure_id
        else None
    )
    grouping = relaxed_site_grouping(workspace.clustering, host)
    multiplicities = _wyckoff_multiplicities(result)
    members, ungrouped = _member_job_ids(workspace, result, context)
    matched = _match_records(previous, ranked, lattice, _match_tolerance_ang(workspace.clustering))
    charge_state = canonical_charge_state(workspace.charge_state) or POSITIVE_MUON_CHARGE_STATE
    records: list[StoppingSite] = []
    for index, site in enumerate(ranked):
        rank = index + 1
        record = matched.get(index) or StoppingSite(id=uuid4(), created_at=utc_now())
        cluster_index = int(site["cluster_index"])  # type: ignore[call-overload]
        wyckoff_label = str(site.get("wyckoff_label", ""))
        job_id = uuid_or_none(site.get("representative_job_id"))
        candidate = context.candidates_by_job.get(job_id) if job_id is not None else None
        completed = context.completed_by_job.get(job_id) if job_id is not None else None
        member_job_ids = members.get(cluster_index) or ([job_id] if job_id is not None else [])
        position = [float(value) for value in site["fractional_position"]]  # type: ignore[attr-defined]
        if candidate is not None:
            site_id: UUID | None = candidate.site.id
        elif completed is not None:
            site_id = completed.site_id
        else:
            site_id = (
                record.representative_site_id if record.representative_job_id == job_id else None
            )
        _set(
            record,
            name=record.name
            if record.name_is_custom
            else default_cluster_site_name(wyckoff_label, rank),
            charge_state=charge_state,
            host_structure_id=workspace.host_structure_id,
            fractional_position=position,
            wyckoff_label=wyckoff_label,
            multiplicity=multiplicities.get(cluster_index),
            relative_energy_ev=site.get("relative_energy_ev"),
            rank=rank,
            origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
            workspace_id=workspace.id,
            cluster_index=cluster_index,
            grouping=dict(grouping),
            representative_site_id=site_id,
            representative_job_id=job_id,
            # A key outlives a reset representative, so rows that used it still find the site.
            source_key=(
                candidate.key
                if candidate is not None
                else (record.source_key if record.representative_job_id == job_id else "")
            ),
            member_job_ids=list(member_job_ids),
            position_spread_ang=_position_spread(position, member_job_ids, context, lattice),
            stale_reason="" if candidate is not None else STALE_REPRESENTATIVE_REASON,
        )
        records.append(record)
    return records, ungrouped


def _single_records(
    document: ProjectDocument,
    grouped_job_ids: set[UUID],
    previous: Sequence[StoppingSite],
    context: _Context,
) -> list[StoppingSite]:
    by_job = {
        record.representative_job_id: record
        for record in previous
        if record.representative_job_id is not None
    }
    by_key = {record.source_key: record for record in previous if record.source_key}
    relative = quantum_source_relative_energies(context.candidates)
    ranks: dict[tuple[UUID | None, str], int] = {}
    records: list[StoppingSite] = []
    used: set[UUID] = set()
    for candidate in context.candidates:
        if candidate.job.id in grouped_job_ids:
            continue
        record = by_job.get(candidate.job.id) or by_key.get(candidate.key)
        if record is None or record.id in used:
            record = StoppingSite(id=uuid4(), created_at=utc_now())
        used.add(record.id)
        charge_state = charge_state_for_job(candidate.job) or POSITIVE_MUON_CHARGE_STATE
        host_id = context.host_by_job.get(candidate.job.id) or candidate.site.source_structure_id
        rank = ranks.get((host_id, charge_state), 0) + 1
        ranks[(host_id, charge_state)] = rank
        completed = context.completed_by_job.get(candidate.job.id)
        position = (
            list(completed.folded_fractional_position)
            if completed is not None
            else list(candidate.site.current_fractional_position())
        )
        _set(
            record,
            name=record.name if record.name_is_custom else relaxed_site_name(candidate),
            charge_state=charge_state,
            host_structure_id=host_id,
            fractional_position=[float(value) for value in position],
            wyckoff_label="",
            multiplicity=None,
            relative_energy_ev=relative.get(candidate.key),
            rank=rank,
            origin_kind=STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
            workspace_id=None,
            cluster_index=None,
            grouping={},
            representative_site_id=candidate.site.id,
            representative_job_id=candidate.job.id,
            source_key=candidate.key,
            member_job_ids=[candidate.job.id],
            position_spread_ang=None,
            pinned=False,
            stale_reason="",
        )
        records.append(record)
    return records


def _orphan_reason(
    document: ProjectDocument, record: StoppingSite, grouped_job_ids: set[UUID]
) -> str:
    if record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
        if record.representative_job_id in grouped_job_ids:
            return STALE_GROUPED_REASON
        return STALE_RELAXATION_REASON
    workspace = (
        document.analysis_workspaces.get(record.workspace_id)
        if record.workspace_id is not None
        else None
    )
    if workspace is None:
        return STALE_ANALYSIS_DELETED_REASON
    if _workspace_result(workspace) is None:
        # A relaxation gone or started again says so, however the grouping came to be cleared.
        job = (
            document.jobs.get(record.representative_job_id)
            if record.representative_job_id is not None
            else None
        )
        if job is None or job.status != JobStatus.COMPLETED:
            return STALE_RELAXATION_REASON
        return STALE_GROUPING_CLEARED_REASON
    return STALE_REGROUPED_REASON


def _settled_pins(
    document: ProjectDocument, grouped: Mapping[UUID, RelaxationAnalysisWorkspace]
) -> dict[str, dict[str, object]]:
    """Return the stored pins with each naming a grouped analysis, header refreshed.

    A pin keeps :data:`~mufinder.persistence.migrations.SUMMARY_PIN_KEYS`; its
    ``grouping`` follows the analysis's current grouping. A pin whose analysis
    is gone or holds no grouping is dropped.
    """

    pins: dict[str, dict[str, object]] = {}
    for charge_state, pin in muon_sites_summary_snapshots(document).items():
        if not isinstance(pin, Mapping):
            continue
        workspace_id = uuid_or_none(pin.get("workspace_id"))
        workspace = grouped.get(workspace_id) if workspace_id is not None else None
        if workspace is None:
            continue
        host = (
            document.structures.get(workspace.host_structure_id)
            if workspace.host_structure_id is not None
            else None
        )
        settled = {key: pin[key] for key in SUMMARY_PIN_KEYS if key in pin}
        settled["grouping"] = to_jsonable(relaxed_site_grouping(workspace.clustering, host))
        pins[str(charge_state)] = settled
    return pins


def _sync_pinned_flags(document: ProjectDocument) -> None:
    pinned = {
        str(charge_state): uuid_or_none(pin.get("workspace_id"))
        for charge_state, pin in muon_sites_summary_snapshots(document).items()
        if isinstance(pin, Mapping)
    }
    for record in document.stopping_sites.values():
        record.pinned = (
            record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
            and record.workspace_id is not None
            and record.stale_reason not in _ORPHAN_REASONS
            and pinned.get(record.charge_state) == record.workspace_id
        )


def reconcile_stopping_sites(document: ProjectDocument | None) -> set[UUID]:
    """Bring ``document.stopping_sites`` and the summary pins in step with the project.

    Builds one record per cluster of every grouped workspace and one per
    eligible relaxed site that no grouped workspace includes, matching
    existing records so ids, custom names and notes survive; refreshes default
    names; keeps an unmatched record only while a downstream row uses it and
    no live record carries its key, marked stale; drops a summary pin whose
    analysis is gone or holds no grouping and refreshes each pin's grouping;
    and sets ``pinned`` on the records of each pinned analysis. Returns the
    ids of the records it added or changed. Idempotent.
    """

    if document is None:
        return set()
    before = {
        record_id: to_jsonable(record) for record_id, record in document.stopping_sites.items()
    }
    context = _context(document)
    existing = list(document.stopping_sites.values())
    previous_by_workspace: dict[UUID, list[StoppingSite]] = {}
    previous_singles: list[StoppingSite] = []
    for record in existing:
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN and record.workspace_id is not None:
            previous_by_workspace.setdefault(record.workspace_id, []).append(record)
        elif record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
            previous_singles.append(record)

    live: list[StoppingSite] = []
    grouped: dict[UUID, RelaxationAnalysisWorkspace] = {}
    grouped_job_ids: set[UUID] = set()
    for workspace in sorted(
        document.analysis_workspaces.values(),
        key=lambda item: (item.position, item.created_at, str(item.id)),
    ):
        result = _workspace_result(workspace)
        if result is None:
            continue
        records, ungrouped = _cluster_records(
            document, workspace, result, previous_by_workspace.get(workspace.id, []), context
        )
        if records:
            grouped[workspace.id] = workspace
            # A relaxation added after the grouping was applied keeps its own record.
            grouped_job_ids |= set(workspace.job_ids) - ungrouped
            live.extend(records)
    live.extend(_single_records(document, grouped_job_ids, previous_singles, context))

    live_ids = {record.id for record in live}
    live_keys = {record.source_key for record in live if record.source_key}
    usage: _UsageIndex | None = None
    kept: list[StoppingSite] = []
    for record in existing:
        if record.id in live_ids:
            # A record that followed its cluster to a new representative leaves its
            # old key behind: a row that still uses that key keeps a stale record of it.
            record = stopping_site_from_dict(before[record.id])  # noqa: PLW2901
            if not record.source_key or record.source_key in live_keys:
                continue
            record.id = uuid4()
            record.created_at = utc_now()
        elif record.source_key and record.source_key in live_keys:
            continue
        if usage is None:
            usage = _usage_index(document)
        if not _kept_record_stays(record, usage):
            continue
        record.stale_reason = _orphan_reason(document, record, grouped_job_ids)
        record.pinned = False
        if not record.name_is_custom and record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN:
            record.name = default_cluster_site_name(record.wyckoff_label, record.rank)
        if record.source_key:
            live_keys.add(record.source_key)
        kept.append(record)

    document.stopping_sites = {
        record.id: record for record in _sorted_records(document, live + kept)
    }
    pins = _settled_pins(document, grouped)
    if pins != muon_sites_summary_snapshots(document):
        document.project.muon_sites_summary = pins
    _sync_pinned_flags(document)
    return {
        record_id
        for record_id, record in document.stopping_sites.items()
        if before.get(record_id) != to_jsonable(record)
    }


def reconcile_after_relaxation_change(
    document: ProjectDocument | None, jobs: Iterable[Job]
) -> None:
    """Reconcile the stopping sites when any of ``jobs`` is a muon relaxation.

    Called when jobs complete, are reset or are removed. A failure is logged
    and never undoes the job change.
    """

    if document is None or not any(
        job.workflow_stage == WorkflowStage.MUON_RELAXATION for job in jobs
    ):
        return
    try:
        reconcile_stopping_sites(document)
    except Exception:  # noqa: BLE001 - the job change stands; the records catch up at the next reconcile.
        LOGGER.exception("Could not reconcile the stopping sites")


# --- the rows of a relaxed-site page --------------------------------------------


@dataclass(frozen=True, slots=True)
class RelaxedSiteRow:
    """One row of a Hyperfine Coupling or Quantum Corrections page.

    ``candidate`` is the eligible relaxed site the row starts from, ``None``
    once there is none. ``charge_label`` is its charge state as the Charge
    column shows it. ``has_job`` says whether the page has a job for the row;
    a row without one is a chosen site that can be taken off the page.
    ``stale_reason`` says why a chosen site with no job yet can no longer be
    run (its relaxation was started again or removed, or its analysis was
    regrouped without it); ``""`` for a row that can. ``leaves_catalogue``
    says whether removing the row takes its site out of the Site catalogue
    (:func:`keys_leaving_catalogue`).
    """

    key: str
    name: str
    candidate: QuantumSourceCandidate | None
    charge_label: str = ""
    has_job: bool = False
    stale_reason: str = ""
    leaves_catalogue: bool = False


def relaxed_site_rows(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    candidates: Sequence[QuantumSourceCandidate] | None = None,
) -> list[RelaxedSiteRow]:
    """Return the rows a relaxed-site page lists, in table order.

    The page's rows are the sites chosen for it and those it has a job for
    (:func:`~mufinder.services.source_candidates.relaxed_site_row_keys`). A
    row whose site is an eligible relaxed site comes in ``candidates`` order
    (default: every eligible site), named by :func:`site_record_names`. A
    chosen site with no job whose site is no longer eligible, or whose record
    is stale, follows, named by its record and greyed with the record's
    reason. A row with a job whose site is no longer eligible is not listed.
    """

    if document is None or definition is None:
        return []
    if candidates is None:
        candidates = eligible_quantum_source_candidates(document)
    keys = relaxed_site_row_keys(document, definition)
    with_job = relaxed_site_job_keys(document, definition)
    wanted = set(keys)
    records = stopping_sites_by_key(document)
    listed = [candidate for candidate in candidates if candidate.key in wanted]
    names = site_record_names(document, listed)
    rows: list[RelaxedSiteRow] = []
    stale: list[RelaxedSiteRow] = []
    for candidate in listed:
        record = records.get(candidate.key)
        reason = (
            record.stale_reason
            if record is not None and record.stale_reason and candidate.key not in with_job
            else ""
        )
        row = RelaxedSiteRow(
            candidate.key,
            names[candidate.key],
            candidate,
            charge_state_label_for_job(candidate.job),
            candidate.key in with_job,
            reason,
        )
        (stale if reason else rows).append(row)
    labels = _stored_source_labels(definition)
    eligible = {candidate.key for candidate in candidates}
    for key in keys:
        if key in eligible or key in with_job:
            continue
        record = records.get(key)
        name = (record.name if record is not None else "") or labels.get(key) or key
        reason = (record.stale_reason if record is not None else "") or STALE_RELAXATION_REASON
        charge = muon_charge_state_label(record.charge_state) if record is not None else ""
        stale.append(RelaxedSiteRow(key, name, None, charge, False, reason))
    leaving = keys_leaving_catalogue(
        document, definition, [row.key for row in stale if not row.has_job]
    )
    if leaving:
        stale = [
            replace(row, leaves_catalogue=True) if row.key in leaving else row for row in stale
        ]
    return rows + stale


def _stored_source_labels(definition: CalculationDefinition) -> dict[str, str]:
    config = definition.parameters.get("configuration")
    sources = config.get("sources") if isinstance(config, Mapping) else None
    return {
        str(source.get("key", "")).strip(): str(source.get("label", "")).strip()
        for source in (sources if isinstance(sources, list) else ())
        if isinstance(source, Mapping) and str(source.get("label", "")).strip()
    }


# --- browsing ----------------------------------------------------------------

#: The ``ui_state`` key holding the Site catalogue's filters.
SITE_CATALOGUE_STATE_KEY = "muon_sites_dialog"
#: The ``Analysis`` filter's value, and the ``Analysis`` column's text, for the
#: sites no analysis groups.
NOT_GROUPED_ANALYSIS = "not_grouped"
NOT_GROUPED_TEXT = "Not grouped"
#: The ``Analysis`` column's text for a kept site whose analysis was deleted.
DELETED_ANALYSIS_TEXT = "Deleted analysis"
#: The route of the Magnetic Fields page, which is also its saved form's owner.
MAGNETIC_FIELDS_ROUTE = "magnetic_fields"


@dataclass(frozen=True, slots=True)
class SiteBrowserRow:
    """One stopping site as the Site catalogue lists and describes it.

    ``analysis_key`` is the analysis's id as text, or
    :data:`NOT_GROUPED_ANALYSIS` for a single relaxation. ``member_count`` is
    ``None`` for a stale site, whose cluster is gone. ``facts`` are the
    facts panel's groups of ``(caption, value)``. ``uses`` are the downstream
    rows that start from the site, one per page row.
    """

    site_id: UUID
    name: str
    charge_state: str
    charge_label: str
    wyckoff_label: str
    relative_energy_ev: float | None
    member_count: int | None
    analysis_key: str
    analysis_name: str
    pinned: bool
    stale_reason: str
    fractional_position: tuple[float, float, float]
    representative_job_id: UUID | None
    facts: tuple[tuple[tuple[str, str], ...], ...]
    uses: tuple[SiteUse, ...]
    notes: str


@dataclass(frozen=True, slots=True)
class SiteCatalogueFilter:
    """The Site catalogue's filters: what is typed, the combos and ``Pinned only``.

    ``charge_state`` and ``analysis`` are ``""`` for every value.
    ``pinned_only`` is the user's choice; it applies only while some listed
    site is pinned (:meth:`matches`), so the catalogue is never empty for
    want of a pin.
    """

    search: str = ""
    charge_state: str = ""
    analysis: str = ""
    pinned_only: bool = True

    def matches(self, row: SiteBrowserRow, *, any_pinned: bool) -> bool:
        """Whether ``row`` is shown under these filters."""

        if self.pinned_only and any_pinned and not row.pinned:
            return False
        if self.charge_state and row.charge_state != self.charge_state:
            return False
        if self.analysis and row.analysis_key != self.analysis:
            return False
        text = self.search.strip().casefold()
        return not text or any(
            text in field.casefold() for field in (row.name, row.wyckoff_label, row.analysis_name)
        )

    def cleared(self) -> SiteCatalogueFilter:
        """These filters with every one cleared, so every site shows."""

        return SiteCatalogueFilter(pinned_only=False)

    def fitted_to(self, rows: Sequence[SiteBrowserRow]) -> SiteCatalogueFilter:
        """These filters with a charge state or analysis that names no row of ``rows`` reset."""

        return replace(
            self,
            charge_state=(
                self.charge_state
                if any(row.charge_state == self.charge_state for row in rows)
                else ""
            ),
            analysis=(
                self.analysis if any(row.analysis_key == self.analysis for row in rows) else ""
            ),
        )


def _charge_order(charge_state: str) -> int:
    order = {state: index for index, state in enumerate(SUMMARY_CHARGE_STATES)}
    return order.get(charge_state, len(order))


def _generation_methods_text(document: ProjectDocument, site_ids: Sequence[UUID | None]) -> str:
    # Deferred: ``project_survey`` imports the analysis workspaces, which import this module.
    from mufinder.services.project_survey import generation_method_label

    counts: dict[str, int] = {}
    for site_id in site_ids:
        site = document.sites.get(site_id) if site_id is not None else None
        label = generation_method_label(site.generation_method if site is not None else None)
        counts[label] = counts.get(label, 0) + 1
    return ", ".join(f"{label} ({count})" for label, count in counts.items()) or "—"


def _site_of_job(job_id: UUID | None, context: _Context) -> UUID | None:
    """The muon site a relaxation job relaxed: its row's site, else the site it is linked to."""

    source = context.completed_by_job.get(job_id) if job_id is not None else None
    if source is not None and source.site_id is not None:
        return source.site_id
    candidate = context.candidates_by_job.get(job_id) if job_id is not None else None
    return candidate.site.id if candidate is not None else None


def _position_text(position: Sequence[float]) -> str:
    return ", ".join(f"{float(value):.4f}" for value in position)


def _row_facts(
    document: ProjectDocument,
    record: StoppingSite,
    analysis_name: str,
    context: _Context,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    job = (
        document.jobs.get(record.representative_job_id)
        if record.representative_job_id is not None
        else None
    )
    representative = [record.representative_job_id] if record.representative_job_id else []
    # A stale site counts no members, so only its representative says how it was found.
    members = representative if record.stale_reason else record.member_job_ids or representative
    found_by = _generation_methods_text(
        document,
        [
            _site_of_job(job_id, context)
            # A reset representative leaves no row, but the record still names its site.
            or (record.representative_site_id if job_id == record.representative_job_id else None)
            for job_id in members
        ],
    )
    if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN:
        origin: tuple[tuple[str, str], ...] = (
            ("Origin", f"{analysis_name}, cluster {record.cluster_index}"),
            ("Grouped by", grouping_method_text(record.grouping) if record.grouping else "—"),
        )
    else:
        origin = (("Origin", "Single relaxation"),)
    wyckoff = record.wyckoff_label
    if wyckoff and record.multiplicity:
        wyckoff = f"{wyckoff} (multiplicity {record.multiplicity})"
    return (
        origin,
        (("Found by", found_by), ("Representative", job.label if job is not None else "—")),
        (("Position", _position_text(record.fractional_position)), ("Wyckoff", wyckoff or "—")),
    )


def _cluster_size(
    record: StoppingSite, clusters: Mapping[int, Mapping[str, object]] | None
) -> int | None:
    """How many relaxations the grouping put in ``record``'s cluster; ``None`` when it is stale.

    The size the workspace's clustering result recorded for the cluster
    (``clusters``, its clusters by index), so a member started again or removed
    since leaves the count alone; the record's members when that cluster cannot
    be found. A stale site counts no members, whatever the record still stores:
    the cluster it came from is gone or changed, and a regrouping may have given
    its index to another cluster.
    """

    if record.stale_reason:
        return None
    cluster = (
        clusters.get(record.cluster_index)
        if clusters is not None and record.cluster_index is not None
        else None
    )
    if cluster is not None:
        size = cluster.get("size")
        if size is None and isinstance(cluster.get("member_indexes"), list):
            size = len(cluster["member_indexes"])  # type: ignore[arg-type]
        try:
            if size is not None and int(size) > 0:  # type: ignore[call-overload]
                return int(size)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            pass
    return len(record.member_job_ids) or 1


def _page_row_names(document: ProjectDocument) -> dict[tuple[SiteUseKind, str], str]:
    """Each downstream row's name as its page gives it, by kind and row key.

    Hyperfine Coupling and Quantum Corrections name a row by its site's record
    (:func:`site_record_names`), as their Site column does; Energy Barriers
    names a path as its paths table does.
    """

    # Deferred: this reaches this module through the summary and the source candidates.
    from mufinder.services.energy_barrier_names import energy_barrier_hop_names

    names: dict[tuple[SiteUseKind, str], str] = {}
    candidates = eligible_quantum_source_candidates(document)
    record_names = site_record_names(document, candidates)
    records = stopping_sites_by_key(document)
    for kind in (SiteUseKind.HYPERFINE_COUPLING, SiteUseKind.QUANTUM_CORRECTIONS):
        # A row whose site is no longer an eligible relaxed site keeps its record's name.
        for key, record in records.items():
            if record.name.strip():
                names[(kind, key)] = record.name.strip()
        for key, name in record_names.items():
            if name.strip():
                names[(kind, key)] = name.strip()
    for key, name in energy_barrier_hop_names(document).items():
        names[(SiteUseKind.ENERGY_BARRIERS, key)] = name
    return names


def site_browser_rows(document: ProjectDocument | None) -> list[SiteBrowserRow]:
    """Return the active host's stopping sites as the Site catalogue lists them.

    In :func:`stopping_sites` order. Each row carries the facts the catalogue
    shows for it, and the downstream rows that use it (:func:`site_usage`).
    The settings the site was relaxed with are read from the relaxation's
    files, when one row is shown (:func:`site_relaxed_with_text`).
    """

    if document is None:
        return []
    records = stopping_sites(document)
    if not records:
        return []
    context = _context(document)
    page_names = _page_row_names(document)
    uses = [
        (replace(use, label=page_names.get((use.kind, use.row_key), use.label)), key, jobs)
        for use, key, jobs in _downstream_uses(document)
    ]
    rows: list[SiteBrowserRow] = []
    # Each workspace's clusters by index, read once however many of its sites are listed.
    clusters_by_workspace: dict[UUID, dict[int, Mapping[str, object]] | None] = {}
    for record in records:
        workspace = (
            document.analysis_workspaces.get(record.workspace_id)
            if record.workspace_id is not None
            else None
        )
        if workspace is not None and record.workspace_id not in clusters_by_workspace:
            result = _workspace_result(workspace)
            clusters_by_workspace[record.workspace_id] = (
                _clusters_by_index(result) if result is not None else None
            )
        clusters = clusters_by_workspace.get(record.workspace_id) if workspace is not None else None
        if record.origin_kind != STOPPING_SITE_CLUSTER_ORIGIN:
            analysis_key, analysis_name = NOT_GROUPED_ANALYSIS, NOT_GROUPED_TEXT
        else:
            analysis_key = str(record.workspace_id)
            analysis_name = workspace.name if workspace is not None else DELETED_ANALYSIS_TEXT
        found: dict[tuple[str, str], SiteUse] = {}
        for use, key, jobs in uses:
            if (key and key == record.source_key) or (
                record.representative_job_id is not None and record.representative_job_id in jobs
            ):
                # One link per page row, however many definitions list it.
                found.setdefault((use.route, use.row_key or use.owner), use)
        rows.append(
            SiteBrowserRow(
                site_id=record.id,
                name=record.name,
                charge_state=record.charge_state,
                charge_label=muon_charge_state_label(record.charge_state).capitalize(),
                wyckoff_label=record.wyckoff_label,
                relative_energy_ev=record.relative_energy_ev,
                member_count=_cluster_size(record, clusters),
                analysis_key=analysis_key,
                analysis_name=analysis_name,
                pinned=record.pinned,
                stale_reason=record.stale_reason,
                fractional_position=(
                    float(record.fractional_position[0]),
                    float(record.fractional_position[1]),
                    float(record.fractional_position[2]),
                ),
                representative_job_id=record.representative_job_id,
                facts=_row_facts(document, record, analysis_name, context),
                uses=tuple(found.values()),
                notes=record.notes,
            )
        )
    return rows


def _settings_value_text(value: object, unit: str = "") -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    magnitude, value_unit = getattr(value, "value", None), getattr(value, "unit", None)
    if isinstance(magnitude, (int, float)) and value_unit:
        # A parsed ``.param`` value with its unit, such as ``700 eV``.
        return f"{magnitude:g} {value_unit}"
    if isinstance(value, (int, float)):
        return f"{value:g} {unit}".strip()
    if isinstance(value, (list, tuple)):
        return "×".join(str(item) for item in value)
    return str(value).strip() or None


def site_relaxed_with_text(
    document: ProjectDocument | None,
    row: SiteBrowserRow,
    output_directory: Callable[[Job], Path | None],
) -> str:
    """Return what the site's representative relaxation ran with, on one line.

    The simulation cell its row stores, named by ``supercell_display_label``,
    then the functional, cut-off energy, k-point grid and spin treatment read
    from the relaxation's own ``.param`` and ``.cell``
    (``"Supercell 2x2x2 · PBE · 700 eV · 4×4×4 k-points"``). The files are
    read only while they are still the relaxation's: when a newer job wrote
    the same seed in its folder they are not. A setting the files do not give
    is left out; ``"—"`` when none is known.
    """

    job = (
        document.jobs.get(row.representative_job_id)
        if document is not None and row.representative_job_id is not None
        else None
    )
    if document is None or job is None:
        return "—"
    parts: list[str] = []
    entry = muon_relaxation_rows_by_job(document).get(job.id)
    if entry is not None:
        # Deferred: ``supercell_assets`` reaches the UEP sources, which reach this module.
        from mufinder.services.supercell_assets import supercell_display_label

        matrix = entry.get("supercell_matrix")
        label = supercell_display_label(
            document, host_structure_id=document.project.host_structure_id, matrix=matrix
        )
        # A saved supercell's own name stands alone, even one starting with a digit; an
        # unsaved matrix (its generated label, ``2x2x2`` or ``[…]``) says what it is.
        generated = supercell_display_label(None, host_structure_id=None, matrix=matrix)
        bare = label == generated and (label[:1].isdigit() or label.startswith("["))
        parts.append(f"Supercell {label}" if bare else label)
    values: dict[str, object] = {}
    if _inputs_are_the_jobs(document, job, output_directory):
        try:
            values = source_relaxation_parameter_values(job, output_directory, observed_only=True)
        except OSError:
            values = {}
    functional = _settings_value_text(values.get("xc_functional"))
    cutoff = _settings_value_text(values.get("cut_off_energy"), "eV")
    grid = _settings_value_text(values.get("kpoint_mp_grid"))
    parts.extend(part for part in (functional, cutoff) if part)
    if grid:
        parts.append(f"{grid} k-points")
    spin = values.get("spin_polarized")
    if isinstance(spin, bool) and spin:
        parts.append("spin polarised")
    return " · ".join(parts) or "—"


def _inputs_are_the_jobs(
    document: ProjectDocument, job: Job, output_directory: Callable[[Job], Path | None]
) -> bool:
    """Whether ``job``'s folder still holds its own inputs: no newer job wrote that seed there."""

    output_dir = output_directory(job)
    if output_dir is None:
        return False

    def seed(candidate: Job) -> str:
        return job_seed_name(candidate, output_directory)

    owners = folder_seed_owners(document.jobs.values(), output_directory, seed)
    return owners.get((normalized_dir_key(output_dir), seed(job))) == job.id


def site_catalogue_filter(
    document: ProjectDocument | None, rows: Sequence[SiteBrowserRow]
) -> SiteCatalogueFilter:
    """Return the filters stored in ``ui_state``, each reset when it names nothing listed.

    With nothing stored, ``Pinned only`` is on: it then shows the pinned sites
    when there are any and every site when there are none.
    """

    raw = document.ui_state.get(SITE_CATALOGUE_STATE_KEY) if document is not None else None
    state = raw if isinstance(raw, Mapping) else {}
    pinned_only = state.get("pinned_only", True)
    return SiteCatalogueFilter(
        search=str(state.get("search") or ""),
        charge_state=str(state.get("charge_state") or ""),
        analysis=str(state.get("analysis") or ""),
        pinned_only=pinned_only if isinstance(pinned_only, bool) else True,
    ).fitted_to(rows)


def store_site_catalogue_filter(
    document: ProjectDocument | None, site_filter: SiteCatalogueFilter
) -> bool:
    """Store ``site_filter`` in ``ui_state``; returns whether the stored value changed."""

    if document is None:
        return False
    state = {
        "search": site_filter.search,
        "charge_state": site_filter.charge_state,
        "analysis": site_filter.analysis,
        "pinned_only": site_filter.pinned_only,
    }
    if document.ui_state.get(SITE_CATALOGUE_STATE_KEY) == state:
        return False
    document.ui_state[SITE_CATALOGUE_STATE_KEY] = state
    return True


def site_catalogue_choices(
    rows: Sequence[SiteBrowserRow],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the ``Charge`` and ``Analysis`` filters' ``(value, text)`` choices after ``All``.

    Only values some site has are offered: charge states in summary order,
    analyses in the order their sites are listed, ``Not grouped`` last.
    """

    charges = sorted(
        {(row.charge_state, row.charge_label) for row in rows},
        key=lambda item: (_charge_order(item[0]), item[0]),
    )
    analyses: dict[str, str] = {}
    for row in rows:
        if row.analysis_key != NOT_GROUPED_ANALYSIS:
            analyses.setdefault(row.analysis_key, row.analysis_name)
    if any(row.analysis_key == NOT_GROUPED_ANALYSIS for row in rows):
        analyses[NOT_GROUPED_ANALYSIS] = NOT_GROUPED_TEXT
    return charges, list(analyses.items())


#: The Site catalogue's columns, in order.
SITE_CATALOGUE_COLUMNS = ("Site", "Charge", "Wyckoff", "ΔE (meV)", "Members", "Analysis", "Pinned")


def site_catalogue_sort_key(row: SiteBrowserRow, column: int) -> tuple[object, ...]:
    """Return what orders ``row`` by column ``column`` of :data:`SITE_CATALOGUE_COLUMNS`.

    Text sorts without regard to case. A site with no energy sorts after every
    energy, and a stale site, which counts no members, after every count, so
    each comes together at the end (at the start once the order is reversed).
    """

    energy = row.relative_energy_ev
    members = row.member_count
    keys: tuple[tuple[object, ...], ...] = (
        (row.name.casefold(),),
        (_charge_order(row.charge_state), row.charge_state),
        (row.wyckoff_label == "", row.wyckoff_label.casefold()),
        (energy is None, energy if energy is not None else 0.0),
        (members is None, members if members is not None else 0),
        (row.analysis_key == NOT_GROUPED_ANALYSIS, row.analysis_name.casefold()),
        (not row.pinned,),
    )
    return keys[column] if 0 <= column < len(keys) else ()


def site_use_link_text(use: SiteUse) -> str:
    """Return a ``Used in`` link's text: the page, the row's name there and an arrow.

    ``"Hyperfine Coupling: 8g · cluster 1 →"``; the Magnetic Fields page has no
    rows, so its link names the page alone and a saved workspace's names the
    workspace.
    """

    # Deferred: ``project_summary`` reaches this module through the magnetic-field results.
    from mufinder.services.project_summary import stage_info

    page = stage_info(use.kind.value).title
    if use.kind is SiteUseKind.MAGNETIC_FIELDS and use.route == MAGNETIC_FIELDS_ROUTE:
        return f"{page} →"
    return f"{page}: {use.label} →"


def site_catalogue_count_text(shown: int, total: int) -> str:
    """Return the count line: ``"3 of 11 sites shown"``."""

    return f"{shown} of {plural(total, 'site')} shown"


def site_catalogue_survey_layer(rows: Sequence[SiteBrowserRow]) -> SurveyLayer | None:
    """Return the shown sites as survey markers, marker ``i`` for row ``i``; ``None`` for none."""

    # Deferred: ``project_survey`` imports the analysis workspaces, which import this module.
    from mufinder.services.project_survey import SurveyLayer, SurveyMarker, SurveyMarkerKind

    if not rows:
        return None
    markers = tuple(
        SurveyMarker(row.fractional_position, SurveyMarkerKind.SITE, row.wyckoff_label, row.name)
        for row in rows
    )
    return SurveyLayer("muon_sites", "", markers)


# --- choosing sites ----------------------------------------------------------

#: Why a site cannot be chosen on a page that already lists it.
ON_PAGE_REASON = "It is already on this page."
#: Why a relaxed-site page cannot use a site whose representative has no eligible relaxation.
NOT_ELIGIBLE_REASON = "It has no completed relaxation to start from."


@dataclass(frozen=True)
class SiteSelectionRequest:
    """What a page asks of the Site catalogue when it opens it to choose sites.

    ``prompt`` is the dialog's title (``Select sites for hyperfine coupling``).
    ``reason`` says why the page cannot use a site, ``""`` when it can; one
    with a ``refresh()`` method (:class:`RelaxedSiteReason`) re-reads the
    project each time the catalogue reloads its sites (:meth:`refresh_reason`).
    ``on_page`` holds the source keys the page already lists; those sites
    cannot be chosen again. With ``many`` any number of sites may be chosen
    and every pinned site the page can use starts chosen; otherwise one.
    ``verb`` and ``noun`` word the accept button (:meth:`accept_label`).
    """

    prompt: str
    reason: Callable[[StoppingSite], str]
    on_page: frozenset[str] = frozenset()
    many: bool = True
    verb: str = "Add"
    noun: tuple[str, str] = ("site", "sites")

    def refresh_reason(self) -> None:
        """Let :attr:`reason` re-read the project, when it can; the catalogue calls it on reload."""

        refresh = getattr(self.reason, "refresh", None)
        if callable(refresh):
            refresh()

    def accept_label(self, count: int) -> str:
        """Return the accept button's text for ``count`` chosen sites: ``Add 2 sites``."""

        if count <= 0:
            return f"{self.verb} {self.noun[1] if self.many else self.noun[0]}"
        return f"{self.verb} {plural(count, *self.noun)}"


def site_selection_reason(
    document: ProjectDocument | None, row: SiteBrowserRow, request: SiteSelectionRequest
) -> str:
    """Return why ``request``'s page cannot use ``row``'s site, ``""`` when it can."""

    record = document.stopping_sites.get(row.site_id) if document is not None else None
    if record is None:
        return STALE_RELAXATION_REASON
    if record.source_key and record.source_key in request.on_page:
        return ON_PAGE_REASON
    return request.reason(record)


def preselected_sites(
    document: ProjectDocument | None,
    rows: Sequence[SiteBrowserRow],
    request: SiteSelectionRequest,
) -> list[UUID]:
    """Return the sites that start chosen: with ``many``, every pinned site the page can use.

    A site whose source key an earlier one already carries is left out.
    """

    if not request.many:
        return []
    chosen: list[UUID] = []
    keys: set[str] = set()
    for row in rows:
        record = document.stopping_sites.get(row.site_id) if document is not None else None
        if (
            record is None
            or not row.pinned
            or record.source_key in keys
            or site_selection_reason(document, row, request)
        ):
            continue
        chosen.append(row.site_id)
        keys.add(record.source_key)
    return chosen


def chosen_source_keys(document: ProjectDocument | None, site_ids: Iterable[UUID]) -> list[str]:
    """Return the source keys of the sites ``site_ids`` name, each once, in order."""

    if document is None:
        return []
    keys: list[str] = []
    for site_id in site_ids:
        record = document.stopping_sites.get(site_id)
        if record is not None and record.source_key and record.source_key not in keys:
            keys.append(record.source_key)
    return keys


class RelaxedSiteReason:
    """Why Hyperfine Coupling or Quantum Corrections cannot use a site, ``""`` when it can.

    A stale site gives its stale reason; a site whose representative is not an
    eligible relaxed site cannot be started from. The eligible sites are read
    once, and again on :meth:`refresh`, so a relaxation that completes while
    the catalogue is open makes its site usable there.
    """

    def __init__(self, document: ProjectDocument | None) -> None:
        self._document = document
        self._eligible: set[str] = set()
        self.refresh()

    def refresh(self) -> None:
        """Read the eligible relaxed sites again."""

        self._eligible = {
            candidate.key for candidate in eligible_quantum_source_candidates(self._document)
        }

    def __call__(self, record: StoppingSite) -> str:
        if record.stale_reason:
            return record.stale_reason
        if not record.source_key or record.source_key not in self._eligible:
            return NOT_ELIGIBLE_REASON
        return ""


def relaxed_site_selection_reason(document: ProjectDocument | None) -> RelaxedSiteReason:
    """Return why Hyperfine Coupling or Quantum Corrections cannot use a site (:class:`RelaxedSiteReason`)."""

    return RelaxedSiteReason(document)


__all__ = [
    "NOT_ELIGIBLE_REASON",
    "ON_PAGE_REASON",
    "RelaxedSiteReason",
    "RelaxedSiteRow",
    "SiteSelectionRequest",
    "chosen_source_keys",
    "preselected_sites",
    "relaxed_site_rows",
    "relaxed_site_selection_reason",
    "site_record_names",
    "site_selection_reason",
    "stopping_sites_by_key",
    "DELETED_ANALYSIS_TEXT",
    "MAGNETIC_FIELDS_ROUTE",
    "NOT_GROUPED_ANALYSIS",
    "NOT_GROUPED_TEXT",
    "SITE_CATALOGUE_COLUMNS",
    "SITE_CATALOGUE_STATE_KEY",
    "STALE_ANALYSIS_DELETED_REASON",
    "STALE_GROUPED_REASON",
    "STALE_GROUPING_CLEARED_REASON",
    "STALE_REGROUPED_REASON",
    "STALE_RELAXATION_REASON",
    "STALE_REPRESENTATIVE_REASON",
    "SiteBrowserRow",
    "SiteCatalogueFilter",
    "SiteUse",
    "SiteUseKind",
    "default_cluster_site_name",
    "keys_leaving_catalogue",
    "pinned_sites_state",
    "pinned_stopping_sites",
    "reconcile_after_relaxation_change",
    "reconcile_stopping_sites",
    "rename_stopping_site",
    "set_site_notes",
    "site_browser_rows",
    "site_catalogue_choices",
    "site_catalogue_count_text",
    "site_catalogue_filter",
    "site_catalogue_sort_key",
    "site_catalogue_survey_layer",
    "site_relaxed_with_text",
    "site_usage",
    "site_use_link_text",
    "store_site_catalogue_filter",
    "stopping_sites_state",
    "stopping_site_by_key",
    "stopping_sites",
]
