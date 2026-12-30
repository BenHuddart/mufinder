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
notes survive. When an analysis's grouping is cleared, custom-annotated cluster
records that are pruned are remembered on the workspace
(``RelaxationAnalysisWorkspace.preserved_site_annotations``) while at least one
member relaxation remains in the workspace and eligible, so re-applying a
grouping restores their custom names, notes and ids by the same matching rule
without leaving dormant entries in ``document.stopping_sites``. A record
nothing matches is removed, unless a downstream row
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
from contextvars import ContextVar
import copy
from dataclasses import dataclass, replace
from enum import StrEnum
import logging
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

import numpy as np

from mufinder.castep_io.gui_metadata import unit_display_text
from mufinder.castep_io.output_parser import (
    force_tolerance_to_ev_per_a,
    parse_converged_climbing_image,
)
from mufinder.castep_io.param_parser import parse_param_assignments
from mufinder.castep_io.ts_parser import TransitionStateImage, parse_transition_state_file
from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    SITE_KIND_STOPPING_SITE,
    SITE_KIND_TRANSITION_STATE,
    SITE_KINDS_BY_CHARGE_PROPERTY,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    CalculationDefinition,
    CalculationRun,
    Job,
    MuonSite,
    ProvenanceRecord,
    RelaxationAnalysisWorkspace,
    Result,
    SiteKind,
    StoppingSite,
    Structure,
    is_transition_state_for_charge,
    magnetic_field_row_owner,
    set_site_kind_for_charge,
    site_transition_state_charges,
    utc_now,
)
from mufinder.domain.text import dimensions_text, grid_text, plural
from mufinder.persistence.codec import (
    float_or_none,
    float_triplet_or_none,
    int_or_none,
    to_jsonable,
    uuid_or_none,
)
from mufinder.persistence.migrations import SUMMARY_PIN_KEYS
from mufinder.persistence.project_codec import (
    decode_preserved_site_annotations,
    stopping_site_from_dict,
)
from mufinder.science.energy_barriers import (
    drift_free_muon_host_fractional,
    nudge_along_transverse_imaginary_mode,
)
from mufinder.science.lattice import (
    nearest_image_distance,
    nearest_image_distance_matrix,
    wrap_fractional,
)
from mufinder.science.muon_distortion import MuonDistortionError, host_frame_muon_fractional
from mufinder.science.relaxation_analysis import (
    RelaxationClusterSummary,
    RelaxedMuonSite,
    muon_fractional_position_from_cell,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    spglib_cell,
    symmetry_operations,
    symmetry_orbit,
)
from mufinder.science.supercell import normalize_supercell_matrix
from mufinder.science.uep_clustering import UEP_GROUPING_METHOD
from mufinder.science.wyckoff_analysis import (
    assign_cluster_wyckoff_sites,
    wyckoff_label_for_position,
)
from mufinder.services.analysis_grouping import cleared_clustering_state, grouping_settings
from mufinder.services.job_paths import (
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
    conflicting_relaxation_outputs,
    folder_seed_owners,
    job_seed_name,
    normalized_dir_key,
)
from mufinder.services.job_results import extract_total_energy, latest_runs_by_job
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
    append_provenance,
    definitions_for_stage,
)
from mufinder.services.project_summary import (
    muon_relaxation_job_for_row,
    muon_relaxation_row_jobs,
)
from mufinder.services.result_files import (
    BAND_FILE_KEY,
    ResultFileNotFoundError,
    resolve_result_file,
)
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    energy_barrier_mutable_source_lists,
    CONVERGED_NEB_PEAK_META,
    SITE_KEY_CHARGE_STATE_PROPERTY,
    CompletedRelaxationAnalysisSource,
    PhononSourceCandidate,
    QuantumSourceCandidate,
    UnrelaxedTransitionStateSource,
    site_geometry_is_converged_neb_peak,
    structure_geometry_fingerprint,
    charge_state_for_job,
    compare_relaxation_comparability,
    completed_muon_relaxation_sources,
    conflicted_relaxation_jobs_by_site_charge,
    eligible_phonon_source_candidates,
    eligible_quantum_source_candidates,
    energy_barrier_generated_sources,
    host_muon_position_from_relaxed_structure,
    job_row_key,
    muon_relaxation_rows_by_job,
    observed_input_files,
    observed_input_settings,
    newest_results_for_calc_type,
    phonon_source_candidate_by_key,
    phonon_source_charge_state,
    phonon_source_is_transition_state,
    quantum_source_relative_energies,
    relaxed_site_job_keys,
    relaxed_site_row_keys,
    result_row_key,
    run_for_result,
    site_charge_state_relaxation_jobs,
    site_key_charge_state,
    site_linked_charge_state,
    site_source_key_for_charge,
    source_relaxation_parameter_values,
    strict_interior_neb_peak,
    structure_from_transition_state_image,
)
from mufinder.services.site_generation_service import uep_site_coordinate_warning
from mufinder.services.uep_grouping import (
    uep_search_lattice,
    uep_source_structure_id,
)
from mufinder.services.uep_results import (
    UEP_CLUSTER_SITE_METHODS,
    normalize_uep_site_label,
    uep_batch_searches,
    uep_cluster_host_positions,
    uep_positions_close,
    uep_source_job_id,
)
from mufinder.services.zpe_ranking import phonon_job_for_row
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
)
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE, HYPERFINE_SET_CALC_TYPE
from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

if TYPE_CHECKING:
    from mufinder.services.project_survey import SurveyLayer

LOGGER = logging.getLogger(__name__)

#: Why a cluster's record is stale while its cluster is still in the grouping.
STALE_REPRESENTATIVE_REASON = "Its representative relaxation was started again or removed."
#: Why a cluster's record is stale while its cluster is still in the grouping and
#: its representative relaxation shares a CASTEP output with another relaxation.
STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON = (
    "Its representative relaxation output conflicts with another relaxation."
)
#: Why a kept record is stale once its analysis is gone.
STALE_ANALYSIS_DELETED_REASON = "Its analysis was deleted."
#: Why a kept record is stale once its analysis's grouping was cleared while its
#: relaxation remains; a relaxation gone or started again reads
#: :data:`STALE_RELAXATION_REASON` instead.
STALE_GROUPING_CLEARED_REASON = "Its analysis's grouping was cleared."
#: Why a kept record is stale once its analysis was regrouped without it while its
#: relaxation remains; a relaxation gone or started again reads
#: :data:`STALE_RELAXATION_REASON` instead.
STALE_REGROUPED_REASON = "Its analysis was regrouped without it."
#: Why a kept single-relaxation record is stale once its relaxation joined a grouping.
STALE_GROUPED_REASON = "Its relaxation was grouped in an analysis."
#: Why a kept record is stale once its relaxation is gone or no longer completed:
#: a single relaxation's, or a cluster's representative even after its analysis
#: has been cleared or regrouped.
STALE_RELAXATION_REASON = "Its relaxation was started again or removed."
#: Why a kept record is stale while its relaxation shares a CASTEP output with
#: another relaxation (:func:`~mufinder.services.job_paths.conflicting_relaxation_outputs`).
STALE_OUTPUT_CONFLICT_REASON = "Its relaxation output conflicts with another relaxation."
#: Why a kept UEP record is stale once its UEP search or source job is gone.
STALE_UEP_SEARCH_REMOVED_REASON = "Its UEP search was removed."
#: Why a kept UEP record is stale once its UEP search was regrouped without it.
STALE_UEP_REGROUPED_REASON = "Its UEP search was regrouped without it."
#: Why a kept generated UEP record is stale once its generated site was removed.
STALE_UEP_SITE_REMOVED_REASON = "Its generated UEP site was removed."
#: Why a kept transition-state record is stale once its underlying site was removed.
STALE_TRANSITION_STATE_REMOVED_REASON = "Its transition state was removed."
#: Why an unsubmitted stopping-site downstream row is stale after reclassification.
STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON = "Reclassified as a transition state."
#: Why an unsubmitted saddle link is stale after reclassification back to a stopping site.
STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON = "Reclassified as a stopping site."

#: The reasons of an orphaned record kept for downstream uses (or preserved
#: annotations on a conflicted single-relaxation record).
_ORPHAN_REASONS = frozenset(
    {
        STALE_ANALYSIS_DELETED_REASON,
        STALE_GROUPING_CLEARED_REASON,
        STALE_REGROUPED_REASON,
        STALE_GROUPED_REASON,
        STALE_RELAXATION_REASON,
        STALE_OUTPUT_CONFLICT_REASON,
        STALE_UEP_SEARCH_REMOVED_REASON,
        STALE_UEP_REGROUPED_REASON,
        STALE_UEP_SITE_REMOVED_REASON,
        STALE_TRANSITION_STATE_REMOVED_REASON,
    }
)

#: Orphan stale reasons for records already superseded by a regrouping or deleted analysis.
_SUPERSEDED_STALE_REASONS = frozenset(
    {
        STALE_REGROUPED_REASON,
        STALE_ANALYSIS_DELETED_REASON,
    }
)
#: Marker stored in a kept cluster record's ``grouping`` once its workspace was regrouped or deleted.
_GROUPING_SUPERSEDED_KEY = "superseded"

#: Position-matching tolerance, in ångström, when a grouping records none or an invalid one.
_DEFAULT_MATCH_TOLERANCE_ANG = 0.25
#: Fallback label when a UEP site's source job has no label or is gone.
_UEP_FALLBACK_JOB_LABEL = "UEP source"
#: Sentinel UUID for single-position Wyckoff matching of UEP sites.
_UEP_WYCKOFF_NO_ID = UUID(int=0)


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
    row owner ``magnetic_field_row:<row.id>`` for Magnetic Fields. ``label``
    is its name there. ``route`` is the navigator route of the page that shows
    the row and ``row_key`` the key of its row on that page (the source key,
    path key, or ``str(row.id)``).
    """

    kind: SiteUseKind
    owner: str
    label: str
    route: str = ""
    row_key: str = ""


def default_cluster_site_name(wyckoff_label: str, rank: int) -> str:
    """Return a cluster record's default name: ``"8g · site 1"`` or ``"Site 1"``."""

    return f"{wyckoff_label} · site {rank}" if wyckoff_label else f"Site {rank}"


def default_uep_site_name(wyckoff_label: str, rank: int) -> str:
    """Return a UEP site record's default name: ``"4c · UEP site 1"`` or ``"UEP site 1"``."""

    return f"{wyckoff_label} · UEP site {rank}" if wyckoff_label else f"UEP site {rank}"


def default_transition_state_name(wyckoff_label: str, rank: int) -> str:
    """Return a transition-state record's default name: ``"4f · TS 1"`` or ``"TS 1"``."""

    return f"{wyckoff_label} · TS {rank}" if wyckoff_label else f"TS {rank}"


def _uep_batch_source_key(raw_job_id: str, representative_index: int) -> str:
    return f"uep:{raw_job_id}:{representative_index}"


def _uep_generated_source_key(site_id: UUID) -> str:
    return f"uep_site:{site_id}"


# --- reading -----------------------------------------------------------------


def _site_order(document: ProjectDocument) -> dict[UUID, int]:
    ordered = sorted(
        document.analysis_workspaces.values(),
        key=lambda workspace: (workspace.position, workspace.created_at, str(workspace.id)),
    )
    return {workspace.id: index for index, workspace in enumerate(ordered)}


def _uep_job_order(document: ProjectDocument) -> dict[UUID, int]:
    order: dict[UUID, int] = {}
    for index, search in enumerate(uep_batch_searches(document)):
        job_id = uuid_or_none(search.source_job_id)
        if job_id is not None:
            order.setdefault(job_id, index)
    return order


def _sorted_records(
    document: ProjectDocument, records: Iterable[StoppingSite]
) -> list[StoppingSite]:
    order = _site_order(document)
    uep_order = _uep_job_order(document)
    charge_order = {state: index for index, state in enumerate(SUMMARY_CHARGE_STATES)}

    def key(record: StoppingSite) -> tuple[object, ...]:
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN:
            origin_rank = 0
            group_rank: tuple[object, ...] = (
                order.get(record.workspace_id, len(order)) if record.workspace_id else 0,
                "",
            )
        elif record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
            origin_rank = 1
            group_rank = (0, "")
        elif record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            origin_rank = 2
            is_generated = record.grouping.get("uep_kind") == "generated"
            job_rank = (
                uep_order.get(record.representative_job_id, len(uep_order))
                if record.representative_job_id is not None
                else len(uep_order)
            )
            group_rank = (
                1 if is_generated else 0,
                job_rank,
                _uep_source_job_label(document, record).casefold(),
            )
        else:
            origin_rank = 3
            group_rank = (0, "")
        return (
            charge_order.get(record.charge_state, len(charge_order)),
            record.charge_state,
            origin_rank,
            group_rank,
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
    document: ProjectDocument | None, candidates: Sequence[PhononSourceCandidate]
) -> dict[str, str]:
    """Return the name of each of ``candidates``' sites, by source key.

    The name of the stopping site that carries the candidate's key
    (:func:`stopping_site_by_key`): ``8g · site 1`` by default, or the name
    given in the Site catalogue. A candidate with no record yet is named by
    :func:`~mufinder.services.muon_sites_summary.relaxed_site_name` (or the
    site's label for an unrelaxed transition state).
    """

    records = stopping_sites_by_key(document)
    names: dict[str, str] = {}
    for candidate in candidates:
        record = records.get(candidate.key)
        if record is not None and record.name.strip():
            names[candidate.key] = record.name
        elif isinstance(candidate, UnrelaxedTransitionStateSource):
            names[candidate.key] = candidate.site.label.strip() or default_transition_state_name(
                "", 1
            )
        else:
            names[candidate.key] = relaxed_site_name(candidate)
    return names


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
class _DownstreamUse:
    """One downstream row together with how it identifies its source stopping site."""

    use: SiteUse
    key: str = ""
    jobs: frozenset[UUID] = frozenset()
    uep_job_id: UUID | None = None
    uep_position: tuple[float, float, float] | None = None
    stopping_site_id: UUID | None = None
    dedup_owner: str = ""


def _uep_record_positions(record: StoppingSite) -> tuple[tuple[float, float, float], ...]:
    """Return the host-cell fractional positions representing a UEP stopping site."""

    primary = float_triplet_or_none(record.fractional_position)
    if primary is None or not all(math.isfinite(value) for value in primary):
        return ()
    asymmetric = float_triplet_or_none(record.grouping.get("asymmetric_fractional_position"))
    if (
        asymmetric is not None
        and all(math.isfinite(value) for value in asymmetric)
        and not uep_positions_close(primary, asymmetric)
    ):
        return (primary, asymmetric)
    return (primary,)


def _uep_match_rank(
    document: ProjectDocument,
    record: StoppingSite,
    entry: _DownstreamUse,
) -> tuple[int, float] | None:
    """Rank how well ``record`` matches a position-carrying UEP downstream use.

    Tier 0: exact ``source_key`` and exact periodic host-cell position.
    Tier 1: same UEP source job and exact periodic host-cell position (including
            a live group's asymmetric-unit representative).
    Tier 2: exact ``source_key`` and approximate position within the UEP grouping
            tolerance (used only when no record matches at tier 0 or 1).
    """

    if record.origin_kind != STOPPING_SITE_UEP_ORIGIN or entry.uep_position is None:
        return None
    positions = _uep_record_positions(record)
    if not positions:
        return None
    exact_position = any(
        uep_positions_close(position, entry.uep_position) for position in positions
    )
    key_match = bool(entry.key) and entry.key == record.source_key
    if key_match and exact_position:
        return (0, 0.0)
    if (
        exact_position
        and entry.uep_job_id is not None
        and record.representative_job_id == entry.uep_job_id
    ):
        return (1, 0.0)
    if key_match:
        lattice = _lattice(document, record.host_structure_id or document.project.host_structure_id)
        if lattice is not None:
            distance = nearest_image_distance(positions[0], entry.uep_position, lattice)
            if distance <= _uep_match_tolerance_ang(record.grouping):
                return (2, float(distance))
    return None


def _resolve_uep_use_record(
    document: ProjectDocument,
    entry: _DownstreamUse,
    records: Sequence[StoppingSite],
) -> StoppingSite | None:
    """Return the single best UEP stopping-site record matching ``entry``, or ``None``."""

    best_key: tuple[int, bool, float, bool] | None = None
    best_record: StoppingSite | None = None
    for record in records:
        rank = _uep_match_rank(document, record, entry)
        if rank is None:
            continue
        tier, distance = rank
        sort_key = (
            tier,
            record.stale_reason in _ORPHAN_REASONS,
            distance,
            not (bool(entry.key) and entry.key == record.source_key),
        )
        if best_key is None or sort_key < best_key:
            best_key = sort_key
            best_record = record
    return best_record


def _use_matches_record(
    document: ProjectDocument,
    record: StoppingSite,
    entry: _DownstreamUse,
) -> bool:
    """Return whether downstream ``entry`` refers to ``record``."""

    if entry.stopping_site_id is not None:
        if record.id == entry.stopping_site_id:
            return True
        return bool(entry.key) and entry.key == record.source_key
    if record.origin_kind == STOPPING_SITE_UEP_ORIGIN and entry.uep_position is not None:
        return _uep_match_rank(document, record, entry) is not None
    key_match = bool(entry.key) and entry.key == record.source_key
    job_match = (
        record.representative_job_id is not None and record.representative_job_id in entry.jobs
    )
    return key_match or job_match


@dataclass(frozen=True, slots=True)
class _UsageIndex:
    """Which downstream rows start from each stopping site."""

    document: ProjectDocument
    entries: tuple[_DownstreamUse, ...]

    def uses(self, record: StoppingSite) -> bool:
        return any(_use_matches_record(self.document, record, entry) for entry in self.entries)

    def uses_other_than_by_id(self, record: StoppingSite) -> bool:
        """Whether a use matches ``record`` other than one naming its id alone."""

        return any(
            _use_matches_record(self.document, record, entry)
            and not (
                entry.stopping_site_id == record.id
                and not (entry.key and entry.key == record.source_key)
            )
            for entry in self.entries
        )

    def used_record_ids(self, records: Sequence[StoppingSite]) -> set[UUID]:
        """Return the ids of records in ``records`` referenced by at least one downstream use."""

        used_ids: set[UUID] = set()
        for entry in self.entries:
            if entry.uep_position is not None:
                target = _resolve_uep_use_record(self.document, entry, records)
                if target is not None:
                    used_ids.add(target.id)
                continue
            for record in records:
                if _use_matches_record(self.document, record, entry):
                    used_ids.add(record.id)
        return used_ids

    def has_uncovered_use(
        self,
        record: StoppingSite,
        covered_by: Sequence[StoppingSite],
        *,
        same_record_in_live: bool = False,
    ) -> bool:
        """Whether ``record`` matches a downstream use that no record in ``covered_by`` covers."""

        for entry in self.entries:
            if record.origin_kind == STOPPING_SITE_UEP_ORIGIN and entry.uep_position is not None:
                record_rank = _uep_match_rank(self.document, record, entry)
                if record_rank is None:
                    continue
                other_ranks = [
                    rank
                    for other in covered_by
                    if (rank := _uep_match_rank(self.document, other, entry)) is not None
                ]
                if not other_ranks:
                    return True
                best_other_tier = min(rank[0] for rank in other_ranks)
                if best_other_tier <= 1:
                    continue
                if not same_record_in_live and record_rank[0] <= 1:
                    return True
                continue
            if not _use_matches_record(self.document, record, entry):
                continue
            if not any(_use_matches_record(self.document, other, entry) for other in covered_by):
                return True
        return False


_SOURCE_KEYED_STAGES = {
    WorkflowStage.HYPERFINE_COUPLING: SiteUseKind.HYPERFINE_COUPLING,
    WorkflowStage.QUANTUM_CORRECTIONS: SiteUseKind.QUANTUM_CORRECTIONS,
}


def _downstream_uses(document: ProjectDocument) -> list[_DownstreamUse]:
    """Return every downstream row with the source key, jobs and optional UEP position it starts from."""

    uses: list[_DownstreamUse] = []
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
    eligible_by_kind: dict[SiteUseKind, set[str]] = {}
    results_by_kind: dict[SiteUseKind, Mapping[UUID, Result]] = {}
    for definition in document.calculations.values():
        kind = _SOURCE_KEYED_STAGES.get(definition.workflow_stage)  # type: ignore[arg-type]
        if kind is None:
            continue
        labels = _stored_source_labels(definition)
        with_job = relaxed_site_job_keys(document, definition)
        eligible_keys = eligible_by_kind.get(kind)
        if eligible_keys is None:
            if kind is SiteUseKind.QUANTUM_CORRECTIONS:
                eligible_keys = {
                    candidate.key
                    for candidate in eligible_phonon_source_candidates(
                        document, include_unrelaxed_transition_states=True
                    )
                }
            else:
                eligible_keys = {
                    candidate.key
                    for candidate in eligible_quantum_source_candidates(document)
                    if not phonon_source_is_transition_state(candidate)
                }
            eligible_by_kind[kind] = eligible_keys
        # The page's rows: the sites chosen for it and those it has a job for.
        for key in relaxed_site_row_keys(document, definition):
            row_key = key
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
            uses.append(_DownstreamUse(use, key=key))
    barrier_labels_by_key: dict[str, str] = {}
    seen_saddle_links: set[tuple[str, UUID | None, str]] = set()
    barrier_sources: list[Mapping[str, object]] = list(energy_barrier_generated_sources(document))
    for definition in document.calculations.values():
        if (
            definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS
            or definition.calc_type != NUDGED_ELASTIC_BAND_SET_CALC_TYPE
        ):
            continue
        config = definition.parameters.get("configuration")
        raw_sources = config.get("sources") if isinstance(config, Mapping) else None
        if isinstance(raw_sources, list):
            for entry in raw_sources:
                if isinstance(entry, Mapping):
                    barrier_sources.append(entry)
    for source in barrier_sources:
        key = str(source.get("key", "")).strip()
        label = str(source.get("label", "")).strip() or key
        if key:
            barrier_labels_by_key[key] = label
        jobs = frozenset(
            job_id
            for job_id in (
                uuid_or_none(source.get("reactant_job_id")),
                uuid_or_none(source.get("product_job_id")),
            )
            if job_id is not None
        )
        if jobs:
            kind = SiteUseKind.ENERGY_BARRIERS
            uses.append(_DownstreamUse(SiteUse(kind, key, label, kind.value, key), jobs=jobs))
        saddle_site_id = uuid_or_none(source.get("saddle_site_id"))
        saddle_source_key = str(source.get("saddle_source_key") or "").strip()
        if saddle_site_id is not None or saddle_source_key:
            link_sig = (key, saddle_site_id, saddle_source_key)
            if link_sig not in seen_saddle_links:
                seen_saddle_links.add(link_sig)
                kind = SiteUseKind.ENERGY_BARRIERS
                uses.append(
                    _DownstreamUse(
                        SiteUse(kind, key, label, kind.value, key),
                        key=saddle_source_key,
                        stopping_site_id=saddle_site_id,
                    )
                )
    for row_settings in _energy_barrier_row_settings_mappings(document):
        for raw_path_key, entry in row_settings.items():
            if not isinstance(entry, Mapping):
                continue
            path_key = str(raw_path_key).strip()
            saddle_site_id = uuid_or_none(entry.get("saddle_site_id"))
            saddle_source_key = str(entry.get("saddle_source_key") or "").strip()
            if saddle_site_id is None and not saddle_source_key:
                continue
            link_sig = (path_key, saddle_site_id, saddle_source_key)
            if link_sig in seen_saddle_links:
                continue
            seen_saddle_links.add(link_sig)
            label = barrier_labels_by_key.get(path_key, path_key)
            kind = SiteUseKind.ENERGY_BARRIERS
            uses.append(
                _DownstreamUse(
                    SiteUse(kind, path_key, label, kind.value, path_key),
                    key=saddle_source_key,
                    stopping_site_id=saddle_site_id,
                )
            )
    for row in sorted(
        document.magnetic_field_rows.values(),
        key=lambda item: (item.position, item.created_at, str(item.id)),
    ):
        if row.stopping_site_id is None:
            continue
        owner = f"magnetic_field_row:{row.id}"
        use = SiteUse(
            SiteUseKind.MAGNETIC_FIELDS,
            owner,
            row.label or "Magnetic fields",
            MAGNETIC_FIELDS_ROUTE,
            str(row.id),
        )
        uses.append(
            _DownstreamUse(
                use,
                stopping_site_id=row.stopping_site_id,
                dedup_owner=owner,
            )
        )
    return uses


def resolve_uep_stopping_site_for_magnetic_field_site(
    document: ProjectDocument,
    raw_site: Mapping[str, object],
    *,
    host_structure_id: UUID | None = None,
) -> StoppingSite | None:
    """Resolve a legacy Magnetic Fields UEP site selection to the best :class:`StoppingSite`.

    Uses the same position-aware ranking as :func:`reconcile_stopping_sites` and
    :func:`site_usage` so a repeated UEP search that reused representative index
    ``0`` for a different minimum never steals an earlier selection.
    """

    uep_sites = [
        record
        for record in document.stopping_sites.values()
        if record.origin_kind == STOPPING_SITE_UEP_ORIGIN
        and (
            host_structure_id is None
            or record.host_structure_id is None
            or record.host_structure_id == host_structure_id
        )
    ]
    if not uep_sites:
        return None
    properties = raw_site.get("properties")
    props = properties if isinstance(properties, Mapping) else {}
    uep_key = _magnetic_field_uep_source_key(raw_site)
    uep_job = uuid_or_none(uep_source_job_id(props))
    uep_position = float_triplet_or_none(raw_site.get("fractional_position"))
    if uep_position is not None and not all(math.isfinite(value) for value in uep_position):
        uep_position = None
    if uep_position is not None:
        entry = _DownstreamUse(
            SiteUse(SiteUseKind.MAGNETIC_FIELDS, "", ""),
            key=uep_key,
            uep_job_id=uep_job,
            uep_position=uep_position,
        )
        return _resolve_uep_use_record(document, entry, uep_sites)
    if uep_key:
        matches = [record for record in uep_sites if record.source_key == uep_key]
        if matches:
            matches.sort(
                key=lambda record: (
                    record.stale_reason in _ORPHAN_REASONS,
                    bool(record.stale_reason),
                    str(record.id),
                )
            )
            return matches[0]
    return None


def _magnetic_field_uep_source_key(site: Mapping[str, object]) -> str:
    """Return the exact UEP stopping-site ``source_key`` a Magnetic Fields form names, or ``""``."""

    explicit = str(site.get("source_key", "")).strip()
    if explicit:
        return explicit
    properties = site.get("properties")
    if not isinstance(properties, Mapping):
        return ""
    generated_id = uuid_or_none(properties.get("generated_site_id"))
    if generated_id is not None:
        return _uep_generated_source_key(generated_id)
    raw_job_id = uep_source_job_id(properties)
    cluster = properties.get("cluster")
    rep_index = (
        int_or_none(cluster.get("representative_index")) if isinstance(cluster, Mapping) else None
    )
    if raw_job_id and rep_index is not None:
        return _uep_batch_source_key(raw_job_id, rep_index)
    return ""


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


def _usage_index(
    document: ProjectDocument,
    without: tuple[UUID, Collection[str]] | None = None,
    *,
    without_pairs: Collection[tuple[UUID, str]] = (),
    without_magnetic_row_ids: Collection[UUID] = (),
) -> _UsageIndex:
    """Index the downstream uses; ``without``, ``without_pairs``, or ``without_magnetic_row_ids`` leave out dropped rows."""

    excluded = {(str(def_id), key) for def_id, key in without_pairs}
    excluded_magnetic = {str(rid) for rid in without_magnetic_row_ids}
    entries: list[_DownstreamUse] = []
    for entry in _downstream_uses(document):
        if without is not None and entry.use.owner == str(without[0]) and entry.key in without[1]:
            continue
        if excluded and (entry.use.owner, entry.key) in excluded:
            continue
        if (
            excluded_magnetic
            and entry.use.kind is SiteUseKind.MAGNETIC_FIELDS
            and entry.use.row_key in excluded_magnetic
        ):
            continue
        entries.append(entry)
    return _UsageIndex(document, tuple(entries))


def _conflicted_relaxation_job_ids(
    document: ProjectDocument,
    *,
    latest_runs: Mapping[UUID, CalculationRun] | None = None,
) -> frozenset[UUID]:
    return frozenset(
        job_id
        for ids in conflicting_relaxation_outputs(document, latest_runs=latest_runs).values()
        for job_id in ids
    )


def _is_annotated_single_relaxation(record: StoppingSite) -> bool:
    return (
        record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        and record.representative_job_id is not None
        and _has_custom_annotation(record)
    )


def _is_preserved_conflicted_record(
    record: StoppingSite,
    conflicted_job_ids: Collection[UUID],
) -> bool:
    return (
        _is_annotated_single_relaxation(record)
        and record.representative_job_id in conflicted_job_ids
    )


def _kept_record_stays(
    record: StoppingSite,
    usage: _UsageIndex,
    conflicted_job_ids: Collection[UUID] = (),
) -> bool:
    """Whether a record no grouping or relaxation backs stays.

    A record stays while a downstream row uses it, or when it is a
    custom-annotated single-relaxation record whose relaxation is disqualified
    by :func:`~mufinder.services.job_paths.conflicting_relaxation_outputs`.
    """

    return usage.uses(record) or _is_preserved_conflicted_record(record, conflicted_job_ids)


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
    candidates = [record for record in kept if record.source_key not in backed]
    if not candidates:
        return set()
    usage = _usage_index(document, without_pairs=dropped)
    conflicted_job_ids = (
        _conflicted_relaxation_job_ids(document)
        if any(_is_annotated_single_relaxation(record) for record in candidates)
        else frozenset()
    )
    return {
        record.source_key
        for record in candidates
        if not _kept_record_stays(record, usage, conflicted_job_ids)
    }


def sites_leaving_catalogue_for_magnetic_rows(
    document: ProjectDocument | None,
    row_ids: Collection[UUID],
) -> list[StoppingSite]:
    """Return orphaned stale stopping sites that leave the Site catalogue when ``row_ids`` go."""

    if document is None or not row_ids:
        return []
    candidate_ids: list[UUID] = []
    seen: set[UUID] = set()
    for row_id in row_ids:
        row = document.magnetic_field_rows.get(row_id)
        if row is None or row.stopping_site_id is None or row.stopping_site_id in seen:
            continue
        site = document.stopping_sites.get(row.stopping_site_id)
        if site is not None and site.stale_reason in _ORPHAN_REASONS:
            seen.add(site.id)
            candidate_ids.append(site.id)
    if not candidate_ids:
        return []
    usage = _usage_index(document, without_magnetic_row_ids=row_ids)
    candidate_records = [document.stopping_sites[site_id] for site_id in candidate_ids]
    conflicted_job_ids = (
        _conflicted_relaxation_job_ids(document)
        if any(_is_annotated_single_relaxation(record) for record in candidate_records)
        else frozenset()
    )
    return [
        record
        for record in candidate_records
        if not _kept_record_stays(record, usage, conflicted_job_ids)
    ]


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
    diffusion paths and magnetic-field sites match by representative relaxation
    job or, for UEP sites, the single best position-consistent stopping site.
    """

    if document is None:
        return []
    records = list(document.stopping_sites.values())
    if all(record.id != site.id for record in records):
        records.append(site)
    uses: list[SiteUse] = []
    seen_magnetic_owners: set[str] = set()
    seen_barrier_keys: set[tuple[str, str]] = set()
    for entry in _downstream_uses(document):
        if site.origin_kind == STOPPING_SITE_UEP_ORIGIN and entry.uep_position is not None:
            target = _resolve_uep_use_record(document, entry, records)
            matched = target is not None and target.id == site.id
        else:
            matched = _use_matches_record(document, site, entry)
        if not matched:
            continue
        if entry.use.kind is SiteUseKind.MAGNETIC_FIELDS:
            dedup_key = entry.dedup_owner or entry.use.owner
            if dedup_key in seen_magnetic_owners:
                continue
            seen_magnetic_owners.add(dedup_key)
        elif entry.use.kind is SiteUseKind.ENERGY_BARRIERS:
            barrier_key = (entry.use.owner, entry.use.row_key)
            if barrier_key in seen_barrier_keys:
                continue
            seen_barrier_keys.add(barrier_key)
        uses.append(entry.use)
    return uses


_ENERGY_BARRIER_SET_CALC_TYPES = frozenset(
    {
        TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
        NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
    }
)


def _energy_barrier_row_settings_mappings(
    document: ProjectDocument,
) -> list[dict[str, Any]]:
    """Return every mutable Energy Barriers ``row_settings`` mapping on ``document``."""

    mappings: list[dict[str, Any]] = []
    form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
    if isinstance(form_state, Mapping):
        raw = form_state.get("row_settings")
        if isinstance(raw, dict):
            mappings.append(raw)
    for definition in document.calculations.values():
        if (
            definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS
            or definition.calc_type not in _ENERGY_BARRIER_SET_CALC_TYPES
        ):
            continue
        config = definition.parameters.get("configuration")
        if not isinstance(config, Mapping):
            continue
        raw = config.get("row_settings")
        if isinstance(raw, dict):
            mappings.append(raw)
    return mappings


# --- reconcile -----------------------------------------------------------------


@dataclass(slots=True)
class _Context:
    """What one reconcile reads from the document, each piece built once."""

    candidates_by_job: dict[UUID, QuantumSourceCandidate]
    candidates: list[QuantumSourceCandidate]
    ts_candidates: list[QuantumSourceCandidate]
    ts_candidates_by_site_charge: dict[tuple[UUID, str], QuantumSourceCandidate]
    ts_conflicted_jobs_by_site_charge: dict[tuple[UUID, str], Job]
    ts_row_jobs_by_site_charge: dict[tuple[UUID, str], Job]
    ts_staged_site_charges: set[tuple[UUID, str]]
    sites_with_relaxation_rows: set[UUID]
    all_candidates_by_job: dict[UUID, QuantumSourceCandidate]
    completed: list[CompletedRelaxationAnalysisSource]
    completed_by_job: dict[UUID, CompletedRelaxationAnalysisSource]
    host_by_job: dict[UUID, UUID]
    conflicted_job_ids: frozenset[UUID]


def _context(document: ProjectDocument) -> _Context:
    latest = latest_runs_by_job(document)
    conflicted_job_ids = _conflicted_relaxation_job_ids(document, latest_runs=latest)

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
    ts_row_jobs_by_site_charge: dict[tuple[UUID, str], Job] = {}
    ts_staged_site_charges: set[tuple[UUID, str]] = set()
    sites_with_relaxation_rows: set[UUID] = set()
    for definition in definitions_for_stage(
        document,
        WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
    ):
        definition_rows = muon_relaxation_row_jobs(document, definition)
        rows.extend(definition_rows)
        host_id = definition.input_structure_ids[0] if definition.input_structure_ids else None
        for _label, row_charge, site_id, job in definition_rows:
            if job is not None and host_id is not None:
                host_by_job.setdefault(job.id, host_id)
            if site_id is not None:
                sites_with_relaxation_rows.add(site_id)
                resolved_charge = charge_state_for_job(job) or canonical_charge_state(row_charge)
                if resolved_charge in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
                    ts_staged_site_charges.add((site_id, resolved_charge))
                    if job is not None:
                        ts_row_jobs_by_site_charge.setdefault((site_id, resolved_charge), job)
    completed = completed_muon_relaxation_sources(
        document, rows, run_for_job=latest.get, total_energy_for_job=total_energy
    )
    all_candidates = eligible_quantum_source_candidates(document)
    equilibrium_candidates = [
        candidate
        for candidate in all_candidates
        if not phonon_source_is_transition_state(candidate)
    ]
    ts_candidates = [
        candidate for candidate in all_candidates if phonon_source_is_transition_state(candidate)
    ]
    ts_by_site_charge: dict[tuple[UUID, str], QuantumSourceCandidate] = {}
    for candidate in ts_candidates:
        charge = charge_state_for_job(candidate.job)
        if charge is not None:
            ts_by_site_charge.setdefault((candidate.site.id, charge), candidate)
    ts_conflicted_jobs_by_site_charge = conflicted_relaxation_jobs_by_site_charge(
        document, latest_runs=latest, excluded_job_ids=conflicted_job_ids
    )
    return _Context(
        candidates_by_job={candidate.job.id: candidate for candidate in equilibrium_candidates},
        candidates=equilibrium_candidates,
        ts_candidates=ts_candidates,
        ts_candidates_by_site_charge=ts_by_site_charge,
        ts_conflicted_jobs_by_site_charge=ts_conflicted_jobs_by_site_charge,
        ts_row_jobs_by_site_charge=ts_row_jobs_by_site_charge,
        ts_staged_site_charges=ts_staged_site_charges,
        sites_with_relaxation_rows=sites_with_relaxation_rows,
        all_candidates_by_job={candidate.job.id: candidate for candidate in all_candidates},
        completed=completed,
        completed_by_job={source.job_id: source for source in completed},
        host_by_job=host_by_job,
        conflicted_job_ids=conflicted_job_ids,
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
    preserved: Sequence[Mapping[str, Any]],
    clusters: Sequence[Mapping[str, object]],
    lattice: np.ndarray | None,
    tolerance: float,
) -> tuple[dict[int, StoppingSite], dict[int, Mapping[str, Any]]]:
    """Pair each ranked cluster with a previous record or remembered annotation of its workspace.

    Stage 1 matches by exact representative relaxation job across both sources:
    live previous records first, then kept orphan records, then remembered
    workspace annotations. Stage 2 matches remaining clusters by nearest-image
    distance within ``tolerance`` (in ångström), preferring live previous
    records first and then the closest remaining kept orphan or remembered
    annotation, with each cluster and candidate used at most once.
    """

    def orphan(record: StoppingSite) -> bool:
        return record.stale_reason in _ORPHAN_REASONS

    matched_records: dict[int, StoppingSite] = {}
    matched_preserved: dict[int, Mapping[str, Any]] = {}
    used_record_ids: set[UUID] = set()
    used_preserved_indices: set[int] = set()

    # Orphans first, so a current record with the same job replaces them.
    by_job_record = {
        record.representative_job_id: record
        for record in sorted(previous, key=lambda item: not orphan(item))
        if record.representative_job_id is not None
    }
    by_job_preserved: dict[UUID, int] = {}
    for entry_index, entry in enumerate(preserved):
        rep_id = uuid_or_none(entry.get("representative_job_id"))
        if rep_id is not None:
            by_job_preserved.setdefault(rep_id, entry_index)

    for index, cluster in enumerate(clusters):
        rep_id = uuid_or_none(cluster.get("representative_job_id"))
        if rep_id is None:
            continue
        record = by_job_record.get(rep_id)
        if record is not None and record.id not in used_record_ids:
            matched_records[index] = record
            used_record_ids.add(record.id)
            continue
        entry_index = by_job_preserved.get(rep_id)
        if entry_index is not None and entry_index not in used_preserved_indices:
            matched_preserved[index] = preserved[entry_index]
            used_preserved_indices.add(entry_index)

    if lattice is None:
        return matched_records, matched_preserved

    # Tuple layout: (is_not_live, distance, source_rank, cluster_index, candidate_index).
    # source_rank: 0 = previous StoppingSite, 1 = preserved annotation.
    pairs: list[tuple[int, float, int, int, int]] = []
    for index, cluster in enumerate(clusters):
        if index in matched_records or index in matched_preserved:
            continue
        cluster_pos = cluster["fractional_position"]
        for record_index, record in enumerate(previous):
            if record.id in used_record_ids:
                continue
            distance = nearest_image_distance(
                record.fractional_position,
                cluster_pos,  # type: ignore[arg-type]
                lattice,
            )
            if distance <= tolerance:
                pairs.append((1 if orphan(record) else 0, distance, 0, index, record_index))
        for entry_index, entry in enumerate(preserved):
            if entry_index in used_preserved_indices:
                continue
            position = float_triplet_or_none(entry.get("fractional_position"))
            if position is None or not all(math.isfinite(value) for value in position):
                continue
            distance = nearest_image_distance(
                position,
                cluster_pos,  # type: ignore[arg-type]
                lattice,
            )
            if distance <= tolerance:
                pairs.append((1, distance, 1, index, entry_index))

    for _not_live, _distance, source_rank, index, candidate_index in sorted(pairs):
        if index in matched_records or index in matched_preserved:
            continue
        if source_rank == 0:
            record = previous[candidate_index]
            if record.id in used_record_ids:
                continue
            matched_records[index] = record
            used_record_ids.add(record.id)
        else:
            if candidate_index in used_preserved_indices:
                continue
            matched_preserved[index] = preserved[candidate_index]
            used_preserved_indices.add(candidate_index)
    return matched_records, matched_preserved


def _has_custom_annotation(record: StoppingSite) -> bool:
    """Return whether ``record`` carries a user-entered custom name or note."""

    return (record.name_is_custom and bool(record.name.strip())) or bool(record.notes.strip())


def _preserved_annotation_from_record(record: StoppingSite) -> dict[str, Any] | None:
    """Serialize a custom-annotated cluster record for workspace-scoped preservation."""

    if not _has_custom_annotation(record):
        return None
    position = float_triplet_or_none(record.fractional_position)
    if position is None or not all(math.isfinite(value) for value in position):
        return None
    name_is_custom = record.name_is_custom and bool(record.name.strip())
    member_ids: list[str] = []
    seen: set[UUID] = set()
    for job_id in record.member_job_ids:
        if job_id not in seen:
            seen.add(job_id)
            member_ids.append(str(job_id))
    if not member_ids and record.representative_job_id is not None:
        member_ids.append(str(record.representative_job_id))
    return {
        "site_id": str(record.id),
        "name": record.name.strip() if name_is_custom else "",
        "name_is_custom": name_is_custom,
        "notes": record.notes if record.notes.strip() else "",
        "representative_job_id": (
            str(record.representative_job_id) if record.representative_job_id is not None else None
        ),
        "member_job_ids": member_ids,
        "fractional_position": [float(value) for value in position],
    }


def _preserved_entry_member_ids(entry: Mapping[str, object]) -> set[UUID]:
    raw_members = entry.get("member_job_ids")
    members = (
        {job_id for job_id in map(uuid_or_none, raw_members) if job_id is not None}
        if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes))
        else set()
    )
    if not members:
        rep_id = uuid_or_none(entry.get("representative_job_id"))
        if rep_id is not None:
            members.add(rep_id)
    return members


def _surviving_workspace_jobs(
    workspace: RelaxationAnalysisWorkspace, context: _Context
) -> set[UUID]:
    eligible_jobs = set(context.completed_by_job) | set(context.candidates_by_job)
    return {job_id for job_id in workspace.job_ids if job_id in eligible_jobs}


def _eligible_preserved_annotations(
    workspace: RelaxationAnalysisWorkspace, context: _Context
) -> list[dict[str, Any]]:
    """Return normalized remembered annotations whose members still survive in ``workspace``."""

    surviving_workspace_jobs = _surviving_workspace_jobs(workspace, context)
    if not surviving_workspace_jobs:
        return []
    return [
        entry
        for entry in decode_preserved_site_annotations(workspace.preserved_site_annotations)
        if _preserved_entry_member_ids(entry) & surviving_workspace_jobs
    ]


def _compute_preserved_annotations(
    workspace: RelaxationAnalysisWorkspace,
    pruned_records: Sequence[StoppingSite],
    workspace_active_site_ids: Collection[UUID],
    context: _Context,
) -> list[dict[str, Any]]:
    """Compute the canonical remembered custom annotations for an ungrouped workspace."""

    surviving_workspace_jobs = _surviving_workspace_jobs(workspace, context)
    workspace_charge = canonical_charge_state(workspace.charge_state) or POSITIVE_MUON_CHARGE_STATE
    workspace_active = set(workspace_active_site_ids)
    by_id: dict[str, dict[str, Any]] = {}

    def _consider(entry: dict[str, Any]) -> None:
        site_id = uuid_or_none(entry.get("site_id"))
        if site_id is None or site_id in workspace_active:
            return
        site_id_text = str(site_id)
        if site_id_text in by_id:
            return
        if not (_preserved_entry_member_ids(entry) & surviving_workspace_jobs):
            return
        by_id[site_id_text] = entry

    ordered_pruned = sorted(
        pruned_records, key=lambda record: record.stale_reason in _ORPHAN_REASONS
    )
    live_rep_jobs = {
        record.representative_job_id
        for record in ordered_pruned
        if record.stale_reason not in _ORPHAN_REASONS
        and record.representative_job_id is not None
        and record.host_structure_id == workspace.host_structure_id
        and (canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE)
        == workspace_charge
    }
    for record in ordered_pruned:
        if record.id in workspace_active:
            continue
        if (
            record.stale_reason in _SUPERSEDED_STALE_REASONS
            or record.grouping.get(_GROUPING_SUPERSEDED_KEY) is True
        ):
            continue
        if record.stale_reason in _ORPHAN_REASONS and record.representative_job_id in live_rep_jobs:
            continue
        if record.host_structure_id != workspace.host_structure_id:
            continue
        record_charge = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
        if record_charge != workspace_charge:
            continue
        entry = _preserved_annotation_from_record(record)
        if entry is not None:
            _consider(entry)
    for entry in decode_preserved_site_annotations(workspace.preserved_site_annotations):
        _consider(entry)

    return [by_id[site_id] for site_id in sorted(by_id)]


def _update_preserved_annotations(
    workspace: RelaxationAnalysisWorkspace,
    pruned_records: Sequence[StoppingSite],
    workspace_active_site_ids: Collection[UUID],
    context: _Context,
) -> None:
    """Capture pruned custom cluster annotations on an ungrouped workspace and prune stale entries."""

    updated = _compute_preserved_annotations(
        workspace, pruned_records, workspace_active_site_ids, context
    )
    if workspace.preserved_site_annotations != updated:
        workspace.preserved_site_annotations = updated


def _hand_on_named_ids(
    live: list[StoppingSite],
    existing: Sequence[StoppingSite],
    named_by_rows: Callable[[], set[UUID]],
) -> None:
    """Give a live record the id of a relaxation's record that rows name and that is gone.

    A relaxation's record leaves the live records when another analysis now
    groups it (its own grouping was cleared, or it is a record that grouping
    took over). The first live record that stands for the relaxation, in tab
    order, takes its id when no row names that record's own id, so rows that
    name the old record stay on the relaxation's site.
    """

    live_ids = {record.id for record in live}
    candidates = [
        record
        for record in existing
        if record.id not in live_ids
        and record.representative_job_id is not None
        and record.origin_kind
        in (STOPPING_SITE_CLUSTER_ORIGIN, STOPPING_SITE_SINGLE_RELAXATION_ORIGIN)
    ]
    if not candidates:
        return
    standing: dict[UUID, int] = {}
    for position, record in enumerate(live):
        if record.representative_job_id is not None and record.origin_kind in (
            STOPPING_SITE_CLUSTER_ORIGIN,
            STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
        ):
            standing.setdefault(record.representative_job_id, position)
    candidates = [r for r in candidates if r.representative_job_id in standing]
    if not candidates:
        return
    named = named_by_rows()
    for record in sorted(candidates, key=lambda item: item.stale_reason in _ORPHAN_REASONS):
        if record.id not in named:
            continue
        position = standing.get(record.representative_job_id)  # type: ignore[arg-type]
        if position is None or live[position].id in named:
            continue
        # A copy: the record stays as it was until the reconcile is written.
        handed = replace(live[position], id=record.id)
        if record.id in _KEEP_SIBLING_ANNOTATIONS.get():
            # A reclassified sibling keeps its name and notes, as its id does.
            _take_annotation(
                handed,
                {
                    "name": record.name,
                    "name_is_custom": record.name_is_custom,
                    "notes": record.notes,
                },
            )
        live[position] = handed
        del standing[record.representative_job_id]  # type: ignore[arg-type]


def _carries_annotation(record: StoppingSite | None, entry: Mapping[str, object]) -> bool:
    """Whether ``record`` carries the custom name and the notes remembered in ``entry``."""

    if record is None:
        return False
    name = str(entry.get("name", "")).strip()
    if (
        entry.get("name_is_custom") is True
        and name
        and not (record.name_is_custom and record.name.strip() == name)
    ):
        return False
    notes = entry.get("notes")
    return not (isinstance(notes, str) and notes.strip() and record.notes != notes)


def _take_annotation(record: StoppingSite, entry: Mapping[str, object]) -> None:
    """Give ``record`` the custom name and the notes a workspace remembers in ``entry``,
    each only where ``record`` has none of its own."""

    raw_name = str(entry.get("name", "")).strip()
    if (
        entry.get("name_is_custom") is True
        and raw_name
        and not (record.name_is_custom and record.name.strip())
    ):
        record.name, record.name_is_custom = raw_name, True
    raw_notes = entry.get("notes")
    if isinstance(raw_notes, str) and raw_notes.strip() and not record.notes.strip():
        record.notes = raw_notes


def _set(record: StoppingSite, **values: object) -> None:
    for name, value in values.items():
        setattr(record, name, value)


def _cluster_records(
    document: ProjectDocument,
    workspace: RelaxationAnalysisWorkspace,
    result: Mapping[str, object],
    previous: Sequence[StoppingSite],
    context: _Context,
    *,
    reserved_ids: set[UUID],
    singles_by_job: dict[UUID, StoppingSite],
    named_by_rows: Callable[[], set[UUID]],
) -> tuple[list[StoppingSite], set[UUID]]:
    """Return the records of ``workspace``'s clusters and its ungrouped relaxation jobs.

    Each cluster is paired with a previous record or remembered annotation of the
    workspace by representative relaxation, else by position
    (:func:`_match_records`). A remembered annotation whose site is now an
    ungrouped relaxation's record, and an unpaired cluster whose representative
    relaxation has an ungrouped record, take that record (from ``singles_by_job``,
    which it then leaves): a record follows its relaxation into and out of a
    grouping. A record without a custom name or notes of its own takes those the
    annotation remembers; an unmatched annotation gives a new record its id when
    that id is free. A remembered site that is in the project no more but that
    rows still name (``named_by_rows``) comes back under its id instead.
    """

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
    tolerance = _match_tolerance_ang(workspace.clustering)
    eligible_preserved = (
        _eligible_preserved_annotations(workspace, context)
        if workspace.preserved_site_annotations
        else []
    )
    matched, preserved_matched = _match_records(
        previous, eligible_preserved, ranked, lattice, tolerance
    )
    workspace_jobs = set(workspace.job_ids)
    ungrouped_records = {record.id: record for record in singles_by_job.values()}
    for index, site in enumerate(ranked):
        if index in matched:
            continue
        # A remembered site that is now an ungrouped relaxation's record is that
        # record; otherwise the representative relaxation's ungrouped record is.
        entry = preserved_matched.get(index)
        entry_id = uuid_or_none(entry.get("site_id")) if entry is not None else None
        if (
            entry_id is not None
            and entry_id not in document.stopping_sites
            and entry_id in named_by_rows()
        ):
            # The relaxation's record, with its own name and notes, under the old id.
            current = singles_by_job.pop(
                uuid_or_none(site.get("representative_job_id")),  # type: ignore[arg-type]
                None,
            )
            if current is not None and current.representative_job_id in workspace_jobs:
                matched[index] = replace(current, id=entry_id)
            continue
        remembered = (
            ungrouped_records.get(uuid_or_none(entry.get("site_id")))  # type: ignore[arg-type]
            if entry is not None
            else None
        )
        if remembered is not None and (
            remembered.representative_job_id not in workspace_jobs
            or remembered.representative_job_id not in _preserved_entry_member_ids(entry)  # type: ignore[arg-type]
        ):
            remembered = None
        own = singles_by_job.get(
            uuid_or_none(site.get("representative_job_id"))  # type: ignore[arg-type]
        )
        if own is not None and own.representative_job_id not in workspace_jobs:
            own = None
        if (
            remembered is not None
            and own is not None
            and own is not remembered
            and own.id in named_by_rows()
            and remembered.id not in named_by_rows()
        ):
            # The new representative's record is the one rows name.
            remembered = None
        single = remembered or own
        if single is None or single.representative_job_id not in workspace_jobs:
            continue
        singles_by_job.pop(single.representative_job_id, None)  # type: ignore[arg-type]
        ungrouped_records.pop(single.id, None)
        if own is not None and own is not single:
            # The representative's own name and notes, given while ungrouped, stay
            # with the site; its record leaves the ungrouped records.
            singles_by_job.pop(own.representative_job_id, None)  # type: ignore[arg-type]
            ungrouped_records.pop(own.id, None)
            single = replace(single)
            _take_annotation(
                single,
                {"name": own.name, "name_is_custom": own.name_is_custom, "notes": own.notes},
            )
        matched[index] = single
    charge_state = canonical_charge_state(workspace.charge_state) or POSITIVE_MUON_CHARGE_STATE
    records: list[StoppingSite] = []
    for index, site in enumerate(ranked):
        rank = index + 1
        existing_match = matched.get(index)
        preserved = preserved_matched.get(index)
        if existing_match is not None:
            # A copy: the record stays as it was until the reconcile is written.
            record = copy.deepcopy(existing_match)
            reserved_ids.add(record.id)
            if preserved is not None:
                _take_annotation(record, preserved)
        elif preserved is not None:
            entry_site_id = uuid_or_none(preserved.get("site_id"))
            record_id = (
                entry_site_id
                if entry_site_id is not None and entry_site_id not in reserved_ids
                else uuid4()
            )
            reserved_ids.add(record_id)
            record = StoppingSite(id=record_id, created_at=utc_now())
            _take_annotation(record, preserved)
        else:
            record = StoppingSite(id=uuid4(), created_at=utc_now())
            reserved_ids.add(record.id)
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
            stale_reason=(
                ""
                if candidate is not None
                else (
                    STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
                    if job_id is not None and job_id in context.conflicted_job_ids
                    else STALE_REPRESENTATIVE_REASON
                )
            ),
        )
        records.append(record)
    return records, ungrouped


def _single_records(
    document: ProjectDocument,
    grouped_job_ids: set[UUID],
    previous: Sequence[StoppingSite],
    context: _Context,
    ungrouped_clusters: dict[UUID, StoppingSite],
) -> list[StoppingSite]:
    """Return one record for each eligible relaxed site that no grouping includes.

    A relaxation keeps its previous ungrouped record, else takes the record of
    the cluster it represented in a grouping that no longer includes it
    (``ungrouped_clusters``, by representative relaxation): a record follows its
    relaxation out of a grouping. That record's custom name and notes stay with
    the analysis (its workspace remembers them), except for the siblings of a
    site being reclassified as a transition state, which keep theirs.
    """

    keep_annotations = _KEEP_SIBLING_ANNOTATIONS.get()
    # Orphans first, so a live record of the same relaxation or key is the one matched.
    ordered = sorted(previous, key=lambda record: record.stale_reason not in _ORPHAN_REASONS)
    by_job = {
        record.representative_job_id: record
        for record in ordered
        if record.representative_job_id is not None
    }
    by_key = {record.source_key: record for record in ordered if record.source_key}
    relative = quantum_source_relative_energies(context.candidates)
    ranks: dict[tuple[UUID | None, str], int] = {}
    records: list[StoppingSite] = []
    used: set[UUID] = set()
    for candidate in context.candidates:
        if candidate.job.id in grouped_job_ids:
            continue
        record = by_job.get(candidate.job.id) or by_key.get(candidate.key)
        if record is None or record.id in used:
            record = ungrouped_clusters.pop(candidate.job.id, None)
            if record is None or record.id in used:
                record = StoppingSite(id=uuid4(), created_at=utc_now())
            elif record.id not in keep_annotations:
                # A copy: the record stays as it was until the reconcile is written.
                record = replace(record, name="", name_is_custom=False, notes="")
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


@dataclass(frozen=True, slots=True)
class _LiveUepCandidate:
    source_key: str
    default_name: str
    host_structure_id: UUID | None
    fractional_position: tuple[float, float, float]
    wyckoff_label: str
    multiplicity: int | None
    relative_energy_ev: float | None
    rank: int
    cluster_index: int | None
    grouping: dict[str, object]
    representative_site_id: UUID | None
    representative_job_id: UUID | None
    tolerance_ang: float


def _resolve_host_id(document: ProjectDocument, structure_id: UUID | None) -> UUID | None:
    """Resolve ``structure_id`` to the project host structure it sits on."""

    active_host_id = document.project.host_structure_id
    if structure_id is None:
        return active_host_id
    current: UUID | None = structure_id
    seen: set[UUID] = set()
    while current is not None and current not in seen:
        if current == active_host_id:
            return active_host_id
        seen.add(current)
        structure = document.structures.get(current)
        if structure is None or structure.parent_structure_id is None:
            return current
        current = structure.parent_structure_id
    return current


def _uep_match_tolerance_ang(summary: Mapping[str, object] | None) -> float:
    if not isinstance(summary, Mapping):
        return _DEFAULT_MATCH_TOLERANCE_ANG
    tolerance = float_or_none(summary.get("threshold_ang"))
    if tolerance is None or tolerance < 0.0:
        return _DEFAULT_MATCH_TOLERANCE_ANG
    return tolerance


def _uep_wyckoff(host: Structure | None, position: Sequence[float]) -> tuple[str, int | None]:
    if host is None or not host.lattice_vectors or not host.species:
        return "", None
    pos = (float(position[0]), float(position[1]), float(position[2]))
    site = RelaxedMuonSite(
        job_id=_UEP_WYCKOFF_NO_ID,
        job_label="000000",
        charge_state="",
        structure_id=host.id,
        site_id=None,
        folded_fractional_position=pos,
        cartesian_position_ang=(0.0, 0.0, 0.0),
        total_energy_ev=0.0,
    )
    cluster = RelaxationClusterSummary(
        cluster_index=1,
        size=1,
        representative_index=0,
        representative_job_id=_UEP_WYCKOFF_NO_ID,
        representative_fractional_position=pos,
        representative_cartesian_position_ang=(0.0, 0.0, 0.0),
        minimum_relative_energy_ev=0.0,
        average_relative_energy_ev=0.0,
        standard_deviation_ev=0.0,
        member_indexes=(0,),
    )
    try:
        (assignment,) = assign_cluster_wyckoff_sites([site], [cluster], host)
    except Exception:  # noqa: BLE001 - degenerate host cells fall back to no Wyckoff label.
        return "", None
    if assignment.match.matched and assignment.match.label:
        return assignment.match.label, assignment.match.multiplicity
    return "", None


def _nearest_host_atoms_text(
    host: Structure | None, position: Sequence[float], *, count: int = 3
) -> str:
    if (
        host is None
        or not host.lattice_vectors
        or not host.species
        or not host.fractional_positions
    ):
        return ""
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    if lattice.shape != (3, 3):
        return ""
    distances: list[tuple[float, str]] = []
    for species, atom_pos in zip(host.species, host.fractional_positions, strict=False):
        if len(atom_pos) != 3:
            continue
        try:
            distance = float(nearest_image_distance(position, atom_pos, lattice))
        except Exception:  # noqa: BLE001
            continue
        if math.isfinite(distance):
            distances.append((distance, str(species)))
    if not distances:
        return ""
    distances.sort(key=lambda item: (item[0], item[1]))
    return ", ".join(f"{species} ({distance:.2f} Å)" for distance, species in distances[:count])


def _match_uep_records(
    document: ProjectDocument,
    previous: Sequence[StoppingSite],
    candidates: Sequence[_LiveUepCandidate],
) -> dict[int, StoppingSite]:
    """Pair each live UEP candidate with a previous UEP record so names and notes survive.

    Matching runs in three passes so unmoved minima keep their identity even when
    a repeat UEP search swaps result indices:
    1. Generated UEP sites match by ``source_key`` or ``representative_site_id``;
       batch UEP candidates match by ``source_key`` only when their periodic
       position is unchanged (or no host lattice is available).
    2. Remaining batch candidates match unchanged periodic positions on the same
       UEP source job and host regardless of result index.
    3. Remaining pairs from the same UEP source job and host match nearest first
       within the grouping tolerance (direct nearest-image distance first, then
       cached symmetry-orbit distance), using matching ``source_key`` only as a
       tie-breaker. Current records are preferred over stale orphans.
    """

    def orphan(record: StoppingSite) -> bool:
        return record.stale_reason in _ORPHAN_REASONS

    matched: dict[int, StoppingSite] = {}
    used: set[UUID] = set()
    ordered_previous = sorted(previous, key=lambda item: not orphan(item))
    by_key = {record.source_key: record for record in ordered_previous if record.source_key}
    by_site = {
        record.representative_site_id: record
        for record in ordered_previous
        if record.representative_site_id is not None
    }
    lattice_cache: dict[UUID | None, np.ndarray | None] = {}

    def lattice_for(host_id: UUID | None) -> np.ndarray | None:
        if host_id not in lattice_cache:
            lattice_cache[host_id] = _lattice(document, host_id)
        return lattice_cache[host_id]

    for index, candidate in enumerate(candidates):
        record = by_key.get(candidate.source_key)
        if record is None and candidate.representative_site_id is not None:
            record = by_site.get(candidate.representative_site_id)
        if record is None or record.id in used:
            continue
        if candidate.representative_site_id is None:
            record_pos = float_triplet_or_none(record.fractional_position)
            same_position = record_pos is not None and uep_positions_close(
                record_pos, candidate.fractional_position
            )
            if not same_position and lattice_for(candidate.host_structure_id) is not None:
                continue
        matched[index] = record
        used.add(record.id)

    exact_pairs: list[tuple[bool, bool, int, int]] = []
    for index, candidate in enumerate(candidates):
        if (
            index in matched
            or candidate.representative_site_id is not None
            or candidate.representative_job_id is None
        ):
            continue
        for record_index, record in enumerate(previous):
            if (
                record.id in used
                or record.representative_job_id != candidate.representative_job_id
                or record.host_structure_id != candidate.host_structure_id
            ):
                continue
            record_pos = float_triplet_or_none(record.fractional_position)
            if record_pos is not None and uep_positions_close(
                record_pos, candidate.fractional_position
            ):
                exact_pairs.append(
                    (
                        orphan(record),
                        record.source_key != candidate.source_key,
                        index,
                        record_index,
                    )
                )
    for _orphan, _different_key, index, record_index in sorted(exact_pairs):
        record = previous[record_index]
        if index in matched or record.id in used:
            continue
        matched[index] = record
        used.add(record.id)

    host_ops_cache: dict[UUID, tuple[np.ndarray, np.ndarray] | None] = {}
    record_orbit_cache: dict[UUID, np.ndarray | None] = {}

    def orbit_for(record: StoppingSite, host: Structure | None) -> np.ndarray | None:
        if record.id in record_orbit_cache:
            return record_orbit_cache[record.id]
        if host is None:
            record_orbit_cache[record.id] = None
            return None
        if host.id not in host_ops_cache:
            cell = spglib_cell(host)
            host_ops_cache[host.id] = (
                symmetry_operations(cell, symprec=SYMMETRY_TOLERANCE_ANG)
                if cell is not None
                else None
            )
        operations = host_ops_cache[host.id]
        if operations is None:
            record_orbit_cache[record.id] = None
            return None
        orbit = symmetry_orbit(
            record.fractional_position,
            operations,
            lattice_vectors=host.lattice_vectors,
            tolerance=1e-5,
        )
        orbit_array = np.asarray(orbit, dtype=float) if orbit else None
        record_orbit_cache[record.id] = orbit_array
        return orbit_array

    pairs: list[tuple[bool, int, float, bool, int, int]] = []
    for index, candidate in enumerate(candidates):
        if index in matched or candidate.representative_job_id is None:
            continue
        lattice = lattice_for(candidate.host_structure_id)
        if lattice is None:
            continue
        host = (
            document.structures.get(candidate.host_structure_id)
            if candidate.host_structure_id is not None
            else None
        )
        candidate_pos = candidate.fractional_position
        for record_index, record in enumerate(previous):
            if (
                record.id in used
                or record.representative_job_id != candidate.representative_job_id
                or record.host_structure_id != candidate.host_structure_id
            ):
                continue
            different_key = record.source_key != candidate.source_key
            distance = nearest_image_distance(record.fractional_position, candidate_pos, lattice)
            if distance <= candidate.tolerance_ang:
                pairs.append((orphan(record), 0, distance, different_key, index, record_index))
                continue
            orbit = orbit_for(record, host)
            if orbit is not None:
                orbit_distance = float(
                    nearest_image_distance_matrix(orbit, [candidate_pos], lattice).min()
                )
                if orbit_distance <= candidate.tolerance_ang:
                    pairs.append(
                        (orphan(record), 1, orbit_distance, different_key, index, record_index)
                    )

    for _orphan, _tier, _distance, _different_key, index, record_index in sorted(pairs):
        record = previous[record_index]
        if index in matched or record.id in used:
            continue
        matched[index] = record
        used.add(record.id)
    return matched


def _uep_records(
    document: ProjectDocument,
    previous: Sequence[StoppingSite],
) -> list[StoppingSite]:
    """Build live UEP stopping-site records from grouped batch searches and orphaned sites."""

    candidates: list[_LiveUepCandidate] = []
    seen_keys: set[str] = set()
    live_positions_by_job: dict[str, list[tuple[float, float, float]]] = {}

    for search in uep_batch_searches(document):
        raw_job_id = search.source_job_id
        job_id = uuid_or_none(raw_job_id)
        summary = search.grouping
        if not isinstance(summary, Mapping):
            continue
        clusters = summary.get("clusters")
        if not isinstance(clusters, (list, tuple)) or not clusters:
            continue
        source_id = uep_source_structure_id(document, job_id) if job_id is not None else None
        host_id = _resolve_host_id(document, source_id)
        host = document.structures.get(host_id) if host_id is not None else None
        lattice = (
            uep_search_lattice(document, host, raw_job_id)
            if host is not None and host.lattice_vectors
            else None
        )
        job = document.jobs.get(job_id) if job_id is not None else None
        job_label = job.label.strip() if job is not None and job.label.strip() else ""
        tolerance = _uep_match_tolerance_ang(summary)

        extracted: list[
            tuple[
                int | None,
                int,
                tuple[float, float, float],
                tuple[float, float, float] | None,
                float | None,
                int,
            ]
        ] = []
        for cluster in clusters:
            if not isinstance(cluster, Mapping):
                continue
            rep_index = int_or_none(cluster.get("representative_index"))
            cluster_index = int_or_none(cluster.get("cluster_index"))
            if rep_index is None or not (0 <= rep_index < len(search.results)):
                continue
            result = search.results[rep_index]
            if not isinstance(result, Mapping):
                continue
            positions = uep_cluster_host_positions(result, cluster, lattice)
            if not positions:
                continue
            fractional = positions[0]
            rep_host = positions[1] if len(positions) > 1 else None
            energy = float_or_none(cluster.get("minimum_energy_ev"))
            if energy is None:
                energy = float_or_none(result.get("classical_energy_ev"))
            size = int_or_none(cluster.get("size"))
            if size is None and isinstance(cluster.get("member_indexes"), list):
                size = len(cluster["member_indexes"])
            member_count = size if size is not None and size > 0 else 1
            extracted.append((cluster_index, rep_index, fractional, rep_host, energy, member_count))

        finite_energies = [item[4] for item in extracted if item[4] is not None]
        min_energy = min(finite_energies) if finite_energies else None
        for rank, (
            cluster_index,
            rep_index,
            fractional,
            rep_host,
            energy,
            member_count,
        ) in enumerate(extracted, start=1):
            source_key = _uep_batch_source_key(raw_job_id, rep_index)
            if source_key in seen_keys:
                continue
            seen_keys.add(source_key)
            job_positions = live_positions_by_job.setdefault(str(raw_job_id), [])
            job_positions.append(fractional)
            if rep_host is not None:
                job_positions.append(rep_host)
            wyckoff_label, multiplicity = _uep_wyckoff(host, fractional)
            grouping: dict[str, object] = {
                "uep_kind": "batch",
                "method": str(summary.get("clustering_method") or UEP_GROUPING_METHOD),
                "member_count": member_count,
            }
            if float_or_none(summary.get("threshold_ang")) is not None:
                grouping["threshold_ang"] = float(summary["threshold_ang"])
            if float_or_none(summary.get("energy_tolerance_ev")) is not None:
                grouping["energy_tolerance_ev"] = float(summary["energy_tolerance_ev"])
            if job_label:
                grouping["source_job_label"] = job_label
            if rep_host is not None:
                grouping["asymmetric_fractional_position"] = [float(value) for value in rep_host]
            candidates.append(
                _LiveUepCandidate(
                    source_key=source_key,
                    default_name=default_uep_site_name(wyckoff_label, rank),
                    host_structure_id=host_id,
                    fractional_position=fractional,
                    wyckoff_label=wyckoff_label,
                    multiplicity=multiplicity,
                    relative_energy_ev=(
                        None if energy is None or min_energy is None else energy - min_energy
                    ),
                    rank=rank,
                    cluster_index=cluster_index,
                    grouping=grouping,
                    representative_site_id=None,
                    representative_job_id=job_id,
                    tolerance_ang=tolerance,
                )
            )

    generated_rank_by_host: dict[UUID | None, int] = {}
    for site in document.sites.values():
        if site.generation_method not in UEP_CLUSTER_SITE_METHODS:
            continue
        fractional = float_triplet_or_none(site.initial_fractional_position)
        if fractional is None or not all(math.isfinite(value) for value in fractional):
            continue
        raw_job_id = uep_source_job_id(site.properties)
        live_positions = live_positions_by_job.get(raw_job_id) if raw_job_id else None
        if live_positions and any(
            uep_positions_close(fractional, live_position) for live_position in live_positions
        ):
            continue
        host_id = _resolve_host_id(document, site.source_structure_id)
        host = document.structures.get(host_id) if host_id is not None else None
        rank = generated_rank_by_host.get(host_id, 0) + 1
        generated_rank_by_host[host_id] = rank
        wyckoff_label, multiplicity = _uep_wyckoff(host, fractional)
        job_id = uuid_or_none(raw_job_id)
        job = document.jobs.get(job_id) if job_id is not None else None
        job_label = (
            job.label.strip()
            if job is not None and job.label.strip()
            else str(site.properties.get("source_job_label") or "").strip()
        )
        cluster_size = int_or_none(site.properties.get("cluster_size"))
        grouping = {
            "uep_kind": "generated",
            "member_count": cluster_size if cluster_size is not None and cluster_size > 0 else 1,
        }
        if job_label:
            grouping["source_job_label"] = job_label
        coordinate_warning = uep_site_coordinate_warning(site)
        if coordinate_warning:
            grouping["coordinate_warning"] = coordinate_warning
        normalized_label = normalize_uep_site_label(site.label)
        default_name = normalized_label or default_uep_site_name(wyckoff_label, rank)
        candidates.append(
            _LiveUepCandidate(
                source_key=_uep_generated_source_key(site.id),
                default_name=default_name,
                host_structure_id=host_id,
                fractional_position=fractional,
                wyckoff_label=wyckoff_label,
                multiplicity=multiplicity,
                relative_energy_ev=None,
                rank=rank,
                cluster_index=int_or_none(site.properties.get("cluster_index")),
                grouping=grouping,
                representative_site_id=site.id,
                representative_job_id=job_id,
                tolerance_ang=_uep_match_tolerance_ang(site.properties),
            )
        )

    matched = _match_uep_records(document, previous, candidates)
    records: list[StoppingSite] = []
    for index, candidate in enumerate(candidates):
        record = matched.get(index) or StoppingSite(id=uuid4(), created_at=utc_now())
        _set(
            record,
            name=record.name if record.name_is_custom else candidate.default_name,
            charge_state="",
            host_structure_id=candidate.host_structure_id,
            fractional_position=[float(value) for value in candidate.fractional_position],
            wyckoff_label=candidate.wyckoff_label,
            multiplicity=candidate.multiplicity,
            relative_energy_ev=candidate.relative_energy_ev,
            rank=candidate.rank,
            origin_kind=STOPPING_SITE_UEP_ORIGIN,
            workspace_id=None,
            cluster_index=candidate.cluster_index,
            grouping=dict(candidate.grouping),
            representative_site_id=candidate.representative_site_id,
            representative_job_id=candidate.representative_job_id,
            source_key=candidate.source_key,
            member_job_ids=[],
            position_spread_ang=None,
            pinned=False,
            stale_reason="",
        )
        records.append(record)
    return records


def _position_wyckoff(host: Structure | None, position: Sequence[float]) -> tuple[str, int | None]:
    if host is None or not host.lattice_vectors or not host.species:
        return "", None
    try:
        match = wyckoff_label_for_position(host, position)
    except Exception:  # noqa: BLE001 - degenerate host cells fall back to no Wyckoff label.
        return "", None
    if match.matched and match.label:
        return match.label, match.multiplicity
    return "", None


def transition_state_metadata_for_charge(
    site: MuonSite, charge_state: str | None
) -> Mapping[str, Any]:
    """Return merged transition-state metadata for ``site`` in ``charge_state``.

    Reads charge-specific entries from ``site.properties["transition_state"]["by_charge"][charge]``
    and merges them over the base ``transition_state`` dictionary.
    """

    raw_meta = site.properties.get("transition_state")
    base_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    by_charge = base_meta.get("by_charge")
    canonical = canonical_charge_state(charge_state) if charge_state else None
    if canonical and isinstance(by_charge, Mapping):
        per_charge = by_charge.get(canonical)
        if isinstance(per_charge, Mapping):
            return {**base_meta, **per_charge}
    return base_meta


def _transition_state_metadata_for_charge(
    site: MuonSite, charge_state: str | None
) -> Mapping[str, Any]:
    return transition_state_metadata_for_charge(site, charge_state)


def _transition_state_host_position(
    document: ProjectDocument,
    site: MuonSite,
    host: Structure | None,
    relaxed_cand: QuantumSourceCandidate | None,
    rows_by_job: Mapping[UUID, Mapping[str, object]],
    *,
    charge_state: str | None = None,
) -> tuple[float, float, float]:
    if relaxed_cand is not None:
        if host is not None:
            try:
                return host_frame_muon_fractional(host, relaxed_cand.structure)
            except (MuonDistortionError, ValueError):
                pass
        from_supercell = host_muon_position_from_relaxed_structure(
            relaxed_cand.structure, rows_by_job.get(relaxed_cand.job.id)
        )
        if from_supercell is not None:
            return from_supercell
    else:
        meta = _transition_state_metadata_for_charge(site, charge_state)
        seed_id = uuid_or_none(meta.get("seed_structure_id"))
        seed_structure = document.structures.get(seed_id) if seed_id is not None else None
        if seed_structure is not None and host is not None and "H:mu" in seed_structure.species:
            seed_site_frac = float_triplet_or_none(meta.get("seed_site_fractional"))
            current_site_frac = (
                float_triplet_or_none(site.initial_fractional_position)
                if site.relaxation_run_id is None
                else None
            )
            unchanged = True
            if seed_site_frac is not None and current_site_frac is not None:
                delta = np.asarray(current_site_frac, dtype=float) - np.asarray(
                    seed_site_frac, dtype=float
                )
                delta = delta - np.round(delta)
                unchanged = float(np.max(np.abs(delta))) <= 1e-7
            if unchanged:
                # The seed's position was saved with the Energy Barriers drift taken
                # out (promoted peaks, nudged saddles), so it is read back the same way.
                try:
                    return drift_free_muon_host_fractional(host, seed_structure)
                except (MuonDistortionError, ValueError):
                    pass
        if site.relaxation_run_id is not None:
            seed_site_frac = float_triplet_or_none(meta.get("seed_site_fractional"))
            if seed_site_frac is not None:
                wrapped = wrap_fractional(seed_site_frac)
                return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))
            initial_frac = float_triplet_or_none(site.initial_fractional_position)
            if initial_frac is not None:
                wrapped = wrap_fractional(initial_frac)
                return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))
    wrapped = wrap_fractional(site.current_fractional_position())
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _transition_state_relative_energy(
    document: ProjectDocument,
    relaxed_cand: QuantumSourceCandidate | None,
    context: _Context,
) -> float | None:
    if (
        relaxed_cand is None
        or relaxed_cand.total_energy_eV is None
        or not math.isfinite(float(relaxed_cand.total_energy_eV))
    ):
        return None
    comparable_eq_energies: list[float] = []
    for eq in context.candidates:
        if eq.total_energy_eV is None or not math.isfinite(float(eq.total_energy_eV)):
            continue
        if compare_relaxation_comparability(document, (eq, relaxed_cand)).comparable:
            comparable_eq_energies.append(float(eq.total_energy_eV))
    if not comparable_eq_energies:
        return None
    return float(relaxed_cand.total_energy_eV) - min(comparable_eq_energies)


@dataclass(frozen=True, slots=True)
class _LiveTransitionState:
    site: MuonSite
    charge_state: str
    source_key: str
    host_structure_id: UUID | None
    fractional_position: tuple[float, float, float]
    wyckoff_label: str
    multiplicity: int | None
    relative_energy_ev: float | None
    ts_stage: str
    representative_job_id: UUID | None
    member_job_ids: tuple[UUID, ...]
    grouping: dict[str, object]
    stale_reason: str = ""


def _transition_state_records(
    document: ProjectDocument,
    previous: Sequence[StoppingSite],
    context: _Context,
) -> list[StoppingSite]:
    """Reconcile unrelaxed, staged, and relaxed transition-state ``MuonSite`` records."""

    ordered_previous = sorted(previous, key=lambda rec: rec.stale_reason in _ORPHAN_REASONS)
    by_key: dict[str, StoppingSite] = {}
    by_site_charge: dict[tuple[UUID, str], StoppingSite] = {}
    by_job: dict[UUID, StoppingSite] = {}
    for rec in ordered_previous:
        if rec.source_key:
            by_key.setdefault(rec.source_key, rec)
        if rec.representative_site_id is not None and rec.charge_state:
            rec_charge = canonical_charge_state(rec.charge_state) or rec.charge_state
            by_site_charge.setdefault((rec.representative_site_id, rec_charge), rec)
        if rec.representative_job_id is not None:
            by_job.setdefault(rec.representative_job_id, rec)

    rows_by_job = muon_relaxation_rows_by_job(document)
    live_items: list[_LiveTransitionState] = []
    for site in document.sites.values():
        for charge_state in site_transition_state_charges(site):
            relaxed_cand = context.ts_candidates_by_site_charge.get((site.id, charge_state))
            conflicted_job = context.ts_conflicted_jobs_by_site_charge.get((site.id, charge_state))
            staged_job = context.ts_row_jobs_by_site_charge.get((site.id, charge_state))
            prev_for_job: StoppingSite | None = None
            stale_reason = ""
            if relaxed_cand is not None:
                ts_stage = "relaxed"
                source_key = relaxed_cand.key
                rep_job_id: UUID | None = relaxed_cand.job.id
                member_jobs: tuple[UUID, ...] = (relaxed_cand.job.id,)
                host_id = (
                    context.host_by_job.get(relaxed_cand.job.id)
                    or _resolve_host_id(document, relaxed_cand.structure.parent_structure_id)
                    or _resolve_host_id(document, site.source_structure_id)
                    or document.project.host_structure_id
                )
            elif conflicted_job is not None:
                ts_stage = "relaxed"
                source_key = site_source_key_for_charge(document, site, charge_state)
                rep_job_id = conflicted_job.id
                member_jobs = ()
                stale_reason = STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
                prev_for_job = by_job.get(conflicted_job.id)
                host_id = (
                    (prev_for_job.host_structure_id if prev_for_job is not None else None)
                    or context.host_by_job.get(conflicted_job.id)
                    or _resolve_host_id(document, site.source_structure_id)
                    or document.project.host_structure_id
                )
            else:
                has_staged_row = (site.id, charge_state) in context.ts_staged_site_charges
                status_staged = (
                    site.status == "staged"
                    and site.id not in context.sites_with_relaxation_rows
                    and charge_state == site_key_charge_state(document, site)
                )
                source_key = site_source_key_for_charge(document, site, charge_state)
                if has_staged_row or status_staged:
                    ts_stage = "staged"
                elif site_geometry_is_converged_neb_peak(document, site, charge_state):
                    ts_stage = "converged_neb_peak"
                else:
                    ts_stage = "unrelaxed"
                rep_job_id = staged_job.id if staged_job is not None else None
                member_jobs = ()
                host_id = (
                    _resolve_host_id(document, site.source_structure_id)
                    or document.project.host_structure_id
                )
            host = document.structures.get(host_id) if host_id is not None else None
            prev_position = (
                float_triplet_or_none(prev_for_job.fractional_position)
                if prev_for_job is not None
                else None
            )
            if (
                stale_reason == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
                and prev_position is not None
                and all(math.isfinite(value) for value in prev_position)
            ):
                position = prev_position
            else:
                position = _transition_state_host_position(
                    document,
                    site,
                    host,
                    relaxed_cand,
                    rows_by_job,
                    charge_state=charge_state,
                )
            wyckoff_label, multiplicity = _position_wyckoff(host, position)
            if (
                stale_reason == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
                and prev_for_job is not None
                and host is None
            ):
                wyckoff_label = prev_for_job.wyckoff_label
                multiplicity = prev_for_job.multiplicity
            rel_energy = _transition_state_relative_energy(document, relaxed_cand, context)
            meta = _transition_state_metadata_for_charge(site, charge_state)
            grouping: dict[str, object] = {"ts_stage": ts_stage}
            ts_origin = str(meta.get("origin") or site.generation_method or "").strip()
            if ts_origin:
                grouping["ts_origin"] = ts_origin
            seed_id = uuid_or_none(meta.get("seed_structure_id"))
            if seed_id is not None:
                grouping["seed_structure_id"] = str(seed_id)
            live_items.append(
                _LiveTransitionState(
                    site=site,
                    charge_state=charge_state,
                    source_key=source_key,
                    host_structure_id=host_id,
                    fractional_position=position,
                    wyckoff_label=wyckoff_label,
                    multiplicity=multiplicity,
                    relative_energy_ev=rel_energy,
                    ts_stage=ts_stage,
                    representative_job_id=rep_job_id,
                    member_job_ids=member_jobs,
                    grouping=grouping,
                    stale_reason=stale_reason,
                )
            )

    stage_order = {"relaxed": 0, "staged": 1, "converged_neb_peak": 2, "unrelaxed": 2}
    live_items.sort(
        key=lambda item: (
            _charge_order(item.charge_state),
            item.charge_state,
            stage_order.get(item.ts_stage, 3),
            item.relative_energy_ev is None,
            item.relative_energy_ev if item.relative_energy_ev is not None else 0.0,
            item.site.label.casefold(),
            str(item.site.id),
        )
    )

    used_ids: set[UUID] = set()
    ranks: dict[tuple[UUID | None, str], int] = {}
    records: list[StoppingSite] = []
    for item in live_items:
        record = (
            by_key.get(item.source_key)
            or by_site_charge.get((item.site.id, item.charge_state))
            or (
                by_job.get(item.representative_job_id)
                if item.representative_job_id is not None
                else None
            )
        )
        if record is None or record.id in used_ids:
            record = StoppingSite(id=uuid4(), created_at=utc_now())
        used_ids.add(record.id)
        rank = ranks.get((item.host_structure_id, item.charge_state), 0) + 1
        ranks[(item.host_structure_id, item.charge_state)] = rank
        _set(
            record,
            name=(
                record.name
                if record.name_is_custom
                else default_transition_state_name(item.wyckoff_label, rank)
            ),
            charge_state=item.charge_state,
            host_structure_id=item.host_structure_id,
            fractional_position=[float(value) for value in item.fractional_position],
            wyckoff_label=item.wyckoff_label,
            multiplicity=item.multiplicity,
            relative_energy_ev=item.relative_energy_ev,
            rank=rank,
            origin_kind=STOPPING_SITE_TRANSITION_STATE_ORIGIN,
            workspace_id=None,
            cluster_index=None,
            grouping=dict(item.grouping),
            representative_site_id=item.site.id,
            representative_job_id=item.representative_job_id,
            source_key=item.source_key,
            member_job_ids=list(item.member_job_ids),
            position_spread_ang=None,
            pinned=False,
            stale_reason=item.stale_reason,
        )
        records.append(record)
    return records


def _has_live_uep_search(document: ProjectDocument, job_id: UUID | None) -> bool:
    if job_id is None:
        return False
    target = str(job_id)
    for search in uep_batch_searches(document):
        if search.source_job_id != target:
            continue
        clusters = search.grouping.get("clusters") if isinstance(search.grouping, Mapping) else None
        if isinstance(clusters, (list, tuple)) and clusters:
            return True
    return False


def _orphan_reason(
    document: ProjectDocument,
    record: StoppingSite,
    grouped_job_ids: set[UUID],
    conflicted_job_ids: Collection[UUID] = (),
) -> str:
    if record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN:
        return STALE_TRANSITION_STATE_REMOVED_REASON
    if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
        if record.grouping.get("uep_kind") == "generated" or record.source_key.startswith(
            "uep_site:"
        ):
            return STALE_UEP_SITE_REMOVED_REASON
        if _has_live_uep_search(document, record.representative_job_id):
            return STALE_UEP_REGROUPED_REASON
        return STALE_UEP_SEARCH_REMOVED_REASON
    if record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
        if record.representative_job_id in grouped_job_ids:
            return STALE_GROUPED_REASON
        if (
            record.representative_job_id is not None
            and record.representative_job_id in conflicted_job_ids
        ):
            return STALE_OUTPUT_CONFLICT_REASON
        return STALE_RELAXATION_REASON
    workspace = (
        document.analysis_workspaces.get(record.workspace_id)
        if record.workspace_id is not None
        else None
    )
    if workspace is None:
        return STALE_ANALYSIS_DELETED_REASON
    # A relaxation gone or no longer completed says so, even after its analysis
    # has been cleared or regrouped without it.
    job = (
        document.jobs.get(record.representative_job_id)
        if record.representative_job_id is not None
        else None
    )
    if job is None or job.status != JobStatus.COMPLETED:
        return STALE_RELAXATION_REASON
    if (
        record.representative_job_id is not None
        and record.representative_job_id in conflicted_job_ids
    ):
        return STALE_OUTPUT_CONFLICT_REASON
    if _workspace_result(workspace) is None:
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


def reconcile_stopping_sites(
    document: ProjectDocument | None, *, prune_stale: bool = True
) -> set[UUID]:
    """Bring ``document.stopping_sites`` and the summary pins in step with the project.

    Builds one record per cluster of every grouped workspace and one per
    eligible relaxed site that no grouped workspace includes, matching
    existing records and any workspace-remembered custom annotations from a
    cleared grouping so ids, custom names and notes survive. Within one
    analysis a record follows its relaxation into and out of the grouping, by
    every route: a cluster no grouping keeps becomes its representative
    relaxation's ungrouped record (without its custom name and notes, which its
    workspace remembers, unless it is a sibling of a site being reclassified),
    and a cluster takes its representative relaxation's ungrouped record, or a
    remembered id that rows still name and no record has. A record rows name
    that leaves the live records hands its id to the live record now standing
    for its relaxation (:func:`_hand_on_named_ids`). When analyses share
    relaxations, a record another analysis still groups can be replaced: a
    known limit. Refreshes default
    names; remembers pruned custom-annotated cluster records on ungrouped
    workspaces while at least one member relaxation remains eligible in the
    workspace; keeps an unmatched record while a downstream row uses it (or
    while it is a custom-annotated single-relaxation record whose relaxation is
    disqualified by :func:`~mufinder.services.job_paths.conflicting_relaxation_outputs`)
    and no live record carries its key, marked stale; drops a summary pin whose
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
    previous_uep: list[StoppingSite] = []
    previous_ts: list[StoppingSite] = []
    for record in existing:
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN and record.workspace_id is not None:
            previous_by_workspace.setdefault(record.workspace_id, []).append(record)
        elif record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
            previous_singles.append(record)
        elif record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            previous_uep.append(record)
        elif record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN:
            previous_ts.append(record)

    ordered_workspaces = sorted(
        document.analysis_workspaces.values(),
        key=lambda item: (item.position, item.created_at, str(item.id)),
    )
    reserved_ids: set[UUID] = {record.id for record in existing}
    named: list[set[UUID]] = []

    def named_by_rows() -> set[UUID]:
        """The record ids downstream rows name, read once."""

        if not named:
            named.append(
                {
                    entry.stopping_site_id
                    for entry in _usage_index(document).entries
                    if entry.stopping_site_id is not None
                }
            )
        return named[0]

    # Each relaxation's ungrouped record, a live one before a stale one.
    singles_by_job: dict[UUID, StoppingSite] = {}
    for record in sorted(previous_singles, key=lambda item: item.stale_reason in _ORPHAN_REASONS):
        if record.representative_job_id is not None:
            singles_by_job.setdefault(record.representative_job_id, record)
    live: list[StoppingSite] = []
    grouped: dict[UUID, RelaxationAnalysisWorkspace] = {}
    grouped_job_ids: set[UUID] = set()
    for workspace in ordered_workspaces:
        result = _workspace_result(workspace)
        if result is None:
            continue
        records, ungrouped = _cluster_records(
            document,
            workspace,
            result,
            previous_by_workspace.get(workspace.id, []),
            context,
            reserved_ids=reserved_ids,
            singles_by_job=singles_by_job,
            named_by_rows=named_by_rows,
        )
        if records:
            grouped[workspace.id] = workspace
            # A relaxation added after the grouping was applied keeps its own record.
            grouped_job_ids |= set(workspace.job_ids) - ungrouped
            live.extend(records)
    clustered_ids = {record.id for record in live}
    # The records of clusters no grouping keeps, by representative relaxation: a
    # live one before a stale one, then one that rows name, then a reclassified
    # sibling with a custom name or notes, then in tab order.
    ungrouped_clusters: dict[UUID, StoppingSite] = {}
    workspace_order = {workspace.id: index for index, workspace in enumerate(ordered_workspaces)}
    left_over = [
        record
        for records_of in previous_by_workspace.values()
        for record in records_of
        if record.id not in clustered_ids and record.representative_job_id is not None
    ]
    keep_annotations = _KEEP_SIBLING_ANNOTATIONS.get()
    contested = len({record.representative_job_id for record in left_over}) < len(left_over)
    left_over.sort(
        key=lambda item: (
            item.stale_reason in _ORPHAN_REASONS,
            contested and item.id not in named_by_rows(),
            not (item.id in keep_annotations and _has_custom_annotation(item)),
            workspace_order.get(item.workspace_id, len(workspace_order)),  # type: ignore[arg-type]
        )
    )
    for record in left_over:
        ungrouped_clusters.setdefault(record.representative_job_id, record)  # type: ignore[arg-type]
    live.extend(
        _single_records(
            document,
            grouped_job_ids,
            [record for record in previous_singles if record.id not in clustered_ids],
            context,
            ungrouped_clusters,
        )
    )
    live.extend(_uep_records(document, previous_uep))
    live.extend(_transition_state_records(document, previous_ts, context))

    _hand_on_named_ids(live, existing, named_by_rows)
    live_ids = {record.id for record in live}
    live_keys = {record.source_key for record in live if record.source_key}
    usage: _UsageIndex | None = None
    kept: list[StoppingSite] = []
    for record in existing:
        is_uep = record.origin_kind == STOPPING_SITE_UEP_ORIGIN
        same_record_in_live = record.id in live_ids
        if same_record_in_live:
            # A record that followed its cluster to a new representative leaves its
            # old key behind: a row that still uses that key keeps a stale record of it.
            record = stopping_site_from_dict(before[record.id])  # noqa: PLW2901
            if not record.source_key or (not is_uep and record.source_key in live_keys):
                continue
        elif not is_uep and record.source_key and record.source_key in live_keys:
            continue
        if usage is None:
            usage = _usage_index(document)
        if prune_stale:
            if is_uep:
                if not usage.has_uncovered_use(
                    record, live + kept, same_record_in_live=same_record_in_live
                ):
                    continue
            elif not (
                # A use by id follows the record; only another use of it needs a copy.
                usage.uses_other_than_by_id(record)
                if same_record_in_live
                else _kept_record_stays(record, usage, context.conflicted_job_ids)
            ):
                continue
        if same_record_in_live:
            record.id = uuid4()
            record.created_at = utc_now()
        record.stale_reason = _orphan_reason(
            document, record, grouped_job_ids, context.conflicted_job_ids
        )
        record.pinned = False
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN:
            workspace = (
                document.analysis_workspaces.get(record.workspace_id)
                if record.workspace_id is not None
                else None
            )
            if (
                workspace is None
                or workspace.id in grouped
                or _workspace_result(workspace) is not None
            ):
                record.grouping = {**record.grouping, _GROUPING_SUPERSEDED_KEY: True}
        if not record.name_is_custom:
            if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN:
                record.name = default_cluster_site_name(record.wyckoff_label, record.rank)
            elif record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
                record.name = default_uep_site_name(record.wyckoff_label, record.rank)
            elif record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN:
                record.name = default_transition_state_name(record.wyckoff_label, record.rank)
        if record.source_key and not is_uep:
            live_keys.add(record.source_key)
        kept.append(record)

    document.stopping_sites = {
        record.id: record for record in _sorted_records(document, live + kept)
    }
    active_ids_by_workspace: dict[UUID, set[UUID]] = {}
    for record in document.stopping_sites.values():
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN and record.workspace_id is not None:
            active_ids_by_workspace.setdefault(record.workspace_id, set()).add(record.id)
    for workspace in ordered_workspaces:
        if workspace.id in grouped:
            if workspace.preserved_site_annotations:
                workspace.preserved_site_annotations = []
            continue
        # As they were before this reconcile: a record that left the grouping has
        # given its workspace its custom name and notes.
        _update_preserved_annotations(
            workspace,
            [
                stopping_site_from_dict(before[record.id])
                for record in previous_by_workspace.get(workspace.id, ())
            ],
            active_ids_by_workspace.get(workspace.id, ()),
            context,
        )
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


def reconcile_after_magnetic_field_change(document: ProjectDocument | None) -> bool:
    """Prune stale orphan stopping sites when a Magnetic Fields form or workspace changes.

    Checks only existing orphan stale records against current downstream uses so
    edits on the Magnetic Fields page never rebuild live stopping sites or
    recompute Wyckoff assignments. A failure is logged and never undoes the
    Magnetic Fields change.
    """

    if document is None:
        return False
    all_records = list(document.stopping_sites.values())
    orphans = [record for record in all_records if record.stale_reason in _ORPHAN_REASONS]
    if not orphans:
        return False
    try:
        used_ids = _usage_index(document).used_record_ids(all_records)
        unused_orphans = [record for record in orphans if record.id not in used_ids]
        conflicted_job_ids = (
            _conflicted_relaxation_job_ids(document)
            if any(_is_annotated_single_relaxation(record) for record in unused_orphans)
            else frozenset()
        )
        stale_to_drop = [
            record
            for record in unused_orphans
            if not _is_preserved_conflicted_record(record, conflicted_job_ids)
        ]
        if not stale_to_drop:
            return False
        drop_ids = {record.id for record in stale_to_drop}
        dropped_by_workspace: dict[UUID, list[StoppingSite]] = {}
        for record in stale_to_drop:
            if (
                record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
                and record.workspace_id is not None
                and _has_custom_annotation(record)
            ):
                workspace = document.analysis_workspaces.get(record.workspace_id)
                if workspace is not None and _workspace_result(workspace) is None:
                    dropped_by_workspace.setdefault(workspace.id, []).append(record)
        staged_updates: dict[UUID, list[dict[str, Any]]] = {}
        if dropped_by_workspace:
            context = _context(document)
            remaining_by_workspace: dict[UUID, set[UUID]] = {}
            for record in document.stopping_sites.values():
                if (
                    record.id not in drop_ids
                    and record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
                    and record.workspace_id is not None
                ):
                    remaining_by_workspace.setdefault(record.workspace_id, set()).add(record.id)
            for workspace_id, dropped in dropped_by_workspace.items():
                workspace = document.analysis_workspaces[workspace_id]
                staged_updates[workspace_id] = _compute_preserved_annotations(
                    workspace,
                    dropped,
                    remaining_by_workspace.get(workspace_id, ()),
                    context,
                )
        for record in stale_to_drop:
            document.stopping_sites.pop(record.id, None)
        for workspace_id, updated in staged_updates.items():
            workspace = document.analysis_workspaces[workspace_id]
            if workspace.preserved_site_annotations != updated:
                workspace.preserved_site_annotations = updated
        return True
    except Exception:  # noqa: BLE001 - the form/workspace change stands; records catch up later.
        LOGGER.exception("Could not prune stale stopping sites after Magnetic Fields change")
        return False


# --- the rows of a relaxed-site page --------------------------------------------


@dataclass(frozen=True, slots=True)
class RelaxedSiteRow:
    """One row of a Hyperfine Coupling or Quantum Corrections page.

    ``candidate`` is the eligible relaxed site (or opt-in unrelaxed transition
    state on Quantum Corrections) the row starts from, ``None`` once there is
    none. ``charge_label`` is its charge state as the Charge column shows it.
    ``has_job`` says whether the page has a job for the row; a row without one
    is a chosen site that can be taken off the page. ``stale_reason`` says why
    a chosen site with no job yet can no longer be run (its relaxation was
    started again or removed, its analysis was regrouped without it, or it was
    reclassified as a transition state); ``""`` for a row that can.
    ``leaves_catalogue`` says whether removing the row takes its site out of
    the Site catalogue (:func:`keys_leaving_catalogue`).
    """

    key: str
    name: str
    candidate: PhononSourceCandidate | None
    charge_label: str = ""
    has_job: bool = False
    stale_reason: str = ""
    leaves_catalogue: bool = False


def relaxed_site_rows(
    document: ProjectDocument | None,
    definition: CalculationDefinition | None,
    candidates: Sequence[PhononSourceCandidate] | None = None,
) -> list[RelaxedSiteRow]:
    """Return the rows a relaxed-site page lists, in table order.

    The page's rows are the sites chosen for it and those it has a job for
    (:func:`~mufinder.services.source_candidates.relaxed_site_row_keys`). A
    row whose site is an eligible relaxed site comes in ``candidates`` order
    (default: every eligible site), named by :func:`site_record_names`. A
    chosen site with no job whose site is no longer eligible, whose record
    is stale, or (for Hyperfine Coupling) whose site was reclassified as a
    transition state follows, named by its record and greyed with the reason.
    A row with a job whose site is no longer eligible is not listed.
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
        reason = ""
        if candidate.key not in with_job:
            if (
                definition.workflow_stage == WorkflowStage.HYPERFINE_COUPLING
                and record is not None
                and record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
            ):
                reason = STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
            elif record is not None and record.stale_reason:
                reason = record.stale_reason
        charge_state = phonon_source_charge_state(candidate)
        charge_label = muon_charge_state_label(charge_state) if charge_state is not None else ""
        row = RelaxedSiteRow(
            candidate.key,
            names[candidate.key],
            candidate,
            charge_label,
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
        if (
            definition.workflow_stage == WorkflowStage.HYPERFINE_COUPLING
            and record is not None
            and record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        ):
            reason = STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
        else:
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
#: The ``Analysis`` filter's value, and the ``Analysis`` column's text, for
#: transition-state records.
TRANSITION_STATE_ANALYSIS = "transition_state"
TRANSITION_STATE_TEXT = "Transition state"
#: The ``Analysis`` column's text for a kept site whose analysis was deleted.
DELETED_ANALYSIS_TEXT = "Deleted analysis"
#: The route of the Magnetic Fields page, which is also its saved form's owner.
MAGNETIC_FIELDS_ROUTE = "magnetic_fields"

SiteCatalogueKind = Literal["all", "stopping_sites", "transition_states"]
SiteSelectionAcceptedKinds = Literal["stopping_sites", "transition_states", "all"]
_VALID_CATALOGUE_KINDS = frozenset({"all", "stopping_sites", "transition_states"})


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
    origin_kind: str = STOPPING_SITE_CLUSTER_ORIGIN
    warning_text: str = ""


@dataclass(frozen=True, slots=True)
class SiteCatalogueFilter:
    """The Site catalogue's filters: what is typed, the combos, ``Pinned only``, and ``kind``.

    ``charge_state`` and ``analysis`` are ``""`` for every value.
    ``pinned_only`` is the user's choice; it applies only while some listed
    site is pinned and ``kind`` is not ``"transition_states"`` (:meth:`matches`),
    so the catalogue is never empty for want of a pin. ``kind`` filters between
    ``"all"``, ``"stopping_sites"`` and ``"transition_states"``.
    """

    search: str = ""
    charge_state: str = ""
    analysis: str = ""
    pinned_only: bool = True
    kind: SiteCatalogueKind = "all"

    def matches(self, row: SiteBrowserRow, *, any_pinned: bool) -> bool:
        """Whether ``row`` is shown under these filters."""

        is_ts = row.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        if self.kind == "stopping_sites" and is_ts:
            return False
        if self.kind == "transition_states" and not is_ts:
            return False
        if self.kind != "transition_states" and self.pinned_only and any_pinned and not row.pinned:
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

        return SiteCatalogueFilter(pinned_only=False, kind="all")

    def fitted_to(self, rows: Sequence[SiteBrowserRow]) -> SiteCatalogueFilter:
        """These filters with a kind, charge state or analysis naming no row of ``rows`` reset."""

        kind: SiteCatalogueKind = self.kind if self.kind in _VALID_CATALOGUE_KINDS else "all"
        if kind == "transition_states" and not any(
            row.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN for row in rows
        ):
            kind = "all"
        elif kind == "stopping_sites" and not any(
            row.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN for row in rows
        ):
            kind = "all"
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
            kind=kind,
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
    candidate = context.all_candidates_by_job.get(job_id) if job_id is not None else None
    return candidate.site.id if candidate is not None else None


def _position_text(position: Sequence[float]) -> str:
    return ", ".join(f"{float(value):.4f}" for value in position)


def _uep_source_job_label(document: ProjectDocument, record: StoppingSite) -> str:
    job = (
        document.jobs.get(record.representative_job_id)
        if record.representative_job_id is not None
        else None
    )
    if job is not None and job.label.strip():
        return job.label.strip()
    stored = record.grouping.get("source_job_label")
    return str(stored).strip() if isinstance(stored, str) and stored.strip() else ""


def _uep_analysis_info(document: ProjectDocument, record: StoppingSite) -> tuple[str, str]:
    label = _uep_source_job_label(document, record)
    if record.grouping.get("uep_kind") == "generated" and not label:
        return "uep:generated", "UEP (generated)"
    display_job = label or _UEP_FALLBACK_JOB_LABEL
    key = (
        f"uep:{record.representative_job_id}"
        if record.representative_job_id is not None
        else f"uep:label:{display_job}"
    )
    return key, f"UEP ({display_job})"


def _uep_grouping_text(grouping: Mapping[str, object]) -> str:
    threshold = float_or_none(grouping.get("threshold_ang"))
    if threshold is not None:
        return f"Symmetry distance within {threshold:g} Å"
    return "Symmetry distance"


def _row_facts(
    document: ProjectDocument,
    record: StoppingSite,
    analysis_name: str,
    context: _Context,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    wyckoff = record.wyckoff_label
    if wyckoff and record.multiplicity:
        wyckoff = f"{wyckoff} (multiplicity {record.multiplicity})"
    if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
        if record.grouping.get("uep_kind") == "generated":
            origin: tuple[tuple[str, str], ...] = (("Origin", "Generated UEP site"),)
        else:
            origin_text = (
                f"{analysis_name}, site {record.cluster_index}"
                if record.cluster_index is not None
                else analysis_name
            )
            origin = (
                ("Origin", origin_text),
                ("Grouped by", _uep_grouping_text(record.grouping)),
            )
        source_job = _uep_source_job_label(document, record) or "—"
        host = (
            document.structures.get(record.host_structure_id)
            if record.host_structure_id is not None
            else None
        ) or (
            document.structures.get(document.project.host_structure_id)
            if document.project.host_structure_id is not None
            else None
        )
        position_group: list[tuple[str, str]] = [
            ("Position", _position_text(record.fractional_position)),
            ("Wyckoff", wyckoff or "—"),
        ]
        nearest = _nearest_host_atoms_text(host, record.fractional_position)
        if nearest:
            position_group.append(("Nearest atoms", nearest))
        return (
            origin,
            (("UEP source job", source_job),),
            tuple(position_group),
        )
    if record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN:
        ts_stage = str(record.grouping.get("ts_stage") or "unrelaxed")
        stage_text = {
            "relaxed": "Relaxed transition state",
            "staged": "Staged transition state",
            "converged_neb_peak": "Converged NEB peak",
            "unrelaxed": "Unrelaxed transition state",
        }.get(ts_stage, TRANSITION_STATE_TEXT)
        job = (
            document.jobs.get(record.representative_job_id)
            if record.representative_job_id is not None
            else None
        )
        found_by = _generation_methods_text(document, [record.representative_site_id])
        host = (
            document.structures.get(record.host_structure_id)
            if record.host_structure_id is not None
            else None
        ) or (
            document.structures.get(document.project.host_structure_id)
            if document.project.host_structure_id is not None
            else None
        )
        pos_group: list[tuple[str, str]] = [
            ("Position", _position_text(record.fractional_position)),
            ("Wyckoff", wyckoff or "—"),
        ]
        nearest = _nearest_host_atoms_text(host, record.fractional_position)
        if nearest:
            pos_group.append(("Nearest atoms", nearest))
        return (
            (("Origin", stage_text),),
            (("Found by", found_by), ("Representative", job.label if job is not None else "—")),
            tuple(pos_group),
        )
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
        has_grouping_info = any(key != _GROUPING_SUPERSEDED_KEY for key in record.grouping)
        origin = (
            ("Origin", f"{analysis_name}, cluster {record.cluster_index}"),
            (
                "Grouped by",
                grouping_method_text(record.grouping) if has_grouping_info else "—",
            ),
        )
    else:
        origin = (("Origin", "Single relaxation"),)
    return (
        origin,
        (("Found by", found_by), ("Representative", job.label if job is not None else "—")),
        (("Position", _position_text(record.fractional_position)), ("Wyckoff", wyckoff or "—")),
    )


def _cluster_size(
    record: StoppingSite, clusters: Mapping[int, Mapping[str, object]] | None
) -> int | None:
    """How many relaxations or UEP optimisations the grouping put in ``record``'s site; ``None`` when stale.

    The size the workspace's clustering result recorded for the cluster
    (``clusters``, its clusters by index), so a member started again or removed
    since leaves the count alone; the record's members when that cluster cannot
    be found. A stale site counts no members, whatever the record still stores:
    the cluster it came from is gone or changed, and a regrouping may have given
    its index to another cluster.
    """

    if record.stale_reason:
        return None
    if record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN:
        return 1 if record.grouping.get("ts_stage") == "relaxed" else None
    if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
        size = int_or_none(record.grouping.get("member_count"))
        return size if size is not None and size > 0 else 1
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
        replace(
            entry,
            use=replace(
                entry.use,
                label=page_names.get((entry.use.kind, entry.use.row_key), entry.use.label),
            ),
        )
        for entry in _downstream_uses(document)
    ]
    uses_by_record_id: dict[UUID, list[SiteUse]] = {}
    seen_magnetic_by_record: dict[UUID, set[str]] = {}

    def _append_browser_use(record_id: UUID, entry: _DownstreamUse) -> None:
        if entry.use.kind is SiteUseKind.MAGNETIC_FIELDS:
            dedup_key = entry.dedup_owner or entry.use.owner
            seen = seen_magnetic_by_record.setdefault(record_id, set())
            if dedup_key in seen:
                return
            seen.add(dedup_key)
        uses_by_record_id.setdefault(record_id, []).append(entry.use)

    for entry in uses:
        if entry.uep_position is not None:
            target = _resolve_uep_use_record(document, entry, records)
            if target is not None:
                _append_browser_use(target.id, entry)
            continue
        for record in records:
            if _use_matches_record(document, record, entry):
                _append_browser_use(record.id, entry)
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
        if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            analysis_key, analysis_name = _uep_analysis_info(document, record)
        elif record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN:
            analysis_key, analysis_name = TRANSITION_STATE_ANALYSIS, TRANSITION_STATE_TEXT
        elif record.origin_kind != STOPPING_SITE_CLUSTER_ORIGIN:
            analysis_key, analysis_name = NOT_GROUPED_ANALYSIS, NOT_GROUPED_TEXT
        else:
            analysis_key = str(record.workspace_id)
            analysis_name = workspace.name if workspace is not None else DELETED_ANALYSIS_TEXT
        charge_label = (
            "—"
            if record.origin_kind == STOPPING_SITE_UEP_ORIGIN or not record.charge_state
            else muon_charge_state_label(record.charge_state).capitalize()
        )
        warning_text = ""
        if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            stored_site = (
                document.sites.get(record.representative_site_id)
                if record.representative_site_id is not None
                else None
            )
            warning_text = (
                uep_site_coordinate_warning(stored_site)
                if stored_site is not None
                else str(record.grouping.get("coordinate_warning") or "")
            )
        found: dict[tuple[str, str], SiteUse] = {}
        for use in uses_by_record_id.get(record.id, ()):
            # One link per page row, however many definitions list it.
            found.setdefault((use.route, use.row_key or use.owner), use)
        rows.append(
            SiteBrowserRow(
                site_id=record.id,
                name=record.name,
                charge_state=record.charge_state,
                charge_label=charge_label,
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
                origin_kind=record.origin_kind,
                warning_text=warning_text,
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
        return f"{magnitude:g} {unit_display_text(value_unit)}"
    if isinstance(value, (int, float)):
        return f"{value:g} {unit}".strip()
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, int) and not isinstance(item, bool) for item in value):
            return grid_text(value)
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
            return dimensions_text(value)
        return ", ".join(str(item) for item in value)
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
    (``"Supercell 2×2×2 · PBE · 700 eV · 4×4×4 k-points"``). The files are
    read only while they are still the relaxation's: when a newer job wrote
    the same seed in its folder they are not. A setting the files do not give
    is left out; ``"—"`` when none is known.
    """

    if row.origin_kind == STOPPING_SITE_UEP_ORIGIN:
        return "—"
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
        # unsaved matrix (its generated label, ``2×2×2`` or ``[…]``) says what it is.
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


def observed_relaxation_settings(
    document: ProjectDocument, job: Job, output_directory: Callable[[Job], Path | None]
) -> dict[str, object] | None:
    """The cut-off energy, basis precision and k-points relaxation ``job`` ran with.

    Read from its own ``.param`` and ``.cell`` while they are still its own
    (no newer job wrote that seed in its folder), each as comparisons store
    it: ``cut_off_energy`` as ``(400.0, "ev")``, ``kpoint_mp_grid`` as
    ``(2, 2, 2)``. A setting the files do not give is left out; ``None`` when
    the files are not the job's.
    """

    if not _inputs_are_the_jobs(document, job, output_directory):
        return None
    try:
        settings = observed_input_settings(job, output_directory)
    except OSError:
        return None
    names = ("cut_off_energy", "basis_precision", "kpoint_mp_grid", "kpoint_mp_spacing")
    return {name: settings[name] for name in names if name in settings}


def relaxation_input_files_found(
    document: ProjectDocument, job: Job, output_directory: Callable[[Job], Path | None]
) -> tuple[bool, bool]:
    """Whether relaxation ``job``'s own ``.param`` and ``.cell`` can be read.

    Both are ``False`` once a newer job has written the same seed in its folder,
    as for :func:`observed_relaxation_settings`.
    """

    if not _inputs_are_the_jobs(document, job, output_directory):
        return False, False
    try:
        return observed_input_files(job, output_directory)
    except OSError:
        return False, False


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
    raw_kind = str(state.get("kind") or "all")
    kind: SiteCatalogueKind = raw_kind if raw_kind in _VALID_CATALOGUE_KINDS else "all"  # type: ignore[assignment]
    return SiteCatalogueFilter(
        search=str(state.get("search") or ""),
        charge_state=str(state.get("charge_state") or ""),
        analysis=str(state.get("analysis") or ""),
        pinned_only=pinned_only if isinstance(pinned_only, bool) else True,
        kind=kind,
    ).fitted_to(rows)


def store_site_catalogue_filter(
    document: ProjectDocument | None, site_filter: SiteCatalogueFilter
) -> bool:
    """Store ``site_filter`` in ``ui_state``; returns whether the stored value changed."""

    if document is None:
        return False
    state: dict[str, object] = {
        "search": site_filter.search,
        "charge_state": site_filter.charge_state,
        "analysis": site_filter.analysis,
        "pinned_only": site_filter.pinned_only,
    }
    if site_filter.kind in _VALID_CATALOGUE_KINDS and site_filter.kind != "all":
        state["kind"] = site_filter.kind
    if document.ui_state.get(SITE_CATALOGUE_STATE_KEY) == state:
        return False
    document.ui_state[SITE_CATALOGUE_STATE_KEY] = state
    return True


def site_catalogue_choices(
    rows: Sequence[SiteBrowserRow],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the ``Charge`` and ``Analysis`` filters' ``(value, text)`` choices after ``All``.

    Only values some site has are offered: charge states in summary order,
    analyses in the order their sites are listed, ``Transition state`` and
    ``Not grouped`` last.
    """

    charges = sorted(
        {(row.charge_state, row.charge_label) for row in rows if row.charge_state},
        key=lambda item: (_charge_order(item[0]), item[0]),
    )
    analyses: dict[str, str] = {}
    for row in rows:
        if row.analysis_key not in (NOT_GROUPED_ANALYSIS, TRANSITION_STATE_ANALYSIS):
            analyses.setdefault(row.analysis_key, row.analysis_name)
    if any(row.analysis_key == TRANSITION_STATE_ANALYSIS for row in rows):
        analyses[TRANSITION_STATE_ANALYSIS] = TRANSITION_STATE_TEXT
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

    ``"Hyperfine Coupling: 8g · cluster 1 →"`` or ``"Magnetic Fields: Site 1 →"``.
    """

    # Deferred: ``project_summary`` reaches this module through the magnetic-field results.
    from mufinder.services.project_summary import stage_info

    page = stage_info(use.kind.value).title
    if not use.label.strip():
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
        SurveyMarker(
            row.fractional_position,
            SurveyMarkerKind.TRANSITION_STATE
            if row.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
            else (
                SurveyMarkerKind.UEP_MINIMUM
                if row.origin_kind == STOPPING_SITE_UEP_ORIGIN
                else SurveyMarkerKind.SITE
            ),
            row.wyckoff_label,
            row.name,
            shape=(
                "diamond" if row.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN else "sphere"
            ),
            color_role=(
                "transition_state_marker"
                if row.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
                else ("uep_minimum" if row.origin_kind == STOPPING_SITE_UEP_ORIGIN else "muon")
            ),
            source=("stopping_site", str(row.site_id)),
        )
        for row in rows
    )
    return SurveyLayer("muon_sites", "", markers)


# --- choosing sites ----------------------------------------------------------

#: Why a site cannot be chosen on a page that already lists it.
ON_PAGE_REASON = "It is already on this page."
#: Why a relaxed-site page cannot use a site whose representative has no eligible relaxation.
NOT_ELIGIBLE_REASON = "It has no completed relaxation to start from."
#: Why a page that requires a relaxed structure cannot use an unrelaxed site.
NEEDS_RELAXED_STRUCTURE_REASON = "Needs a relaxed structure."
#: Why a stopping-site-only picker rejects a transition state.
TRANSITION_STATE_NOT_ACCEPTED_REASON = "Transition states cannot be chosen here."
#: Why a transition-state-only picker rejects an equilibrium stopping site.
STOPPING_SITE_NOT_ACCEPTED_REASON = "Only transition states can be chosen here."


def stale_site_reason(record: StoppingSite) -> str:
    """Return ``record.stale_reason``, allowing every live site (relaxed or UEP)."""

    return record.stale_reason


@dataclass(frozen=True)
class SiteSelectionRequest:
    """What a page asks of the Site catalogue when it opens it to choose sites.

    ``prompt`` is the dialog's title (``Select sites for hyperfine coupling``).
    ``reason`` says why the page cannot use a site, ``""`` when it can; one
    with a ``refresh()`` method (:class:`RelaxedSiteReason`) re-reads the
    project each time the catalogue reloads its sites (:meth:`refresh_reason`).
    ``on_page`` holds the source keys the page already lists; those sites
    cannot be chosen again unless ``allow_already_selected`` is ``True`` (they
    still start unticked so opening the picker never duplicates existing rows
    by accident). ``allow_unrelaxed`` controls whether unrelaxed UEP or
    transition-state sites can be chosen (``False`` by default, giving
    :data:`NEEDS_RELAXED_STRUCTURE_REASON`). ``accepted_kinds`` restricts the
    picker to ``"stopping_sites"`` (default), ``"transition_states"``, or
    ``"all"``. With ``many`` any number of sites may be chosen and every pinned
    site the page can use and does not list yet starts chosen; otherwise one.
    ``verb`` and ``noun`` word the accept button (:meth:`accept_label`).
    """

    prompt: str
    reason: Callable[[StoppingSite], str] = stale_site_reason
    on_page: frozenset[str] = frozenset()
    many: bool = True
    verb: str = "Add"
    noun: tuple[str, str] = ("site", "sites")
    allow_unrelaxed: bool = False
    allow_already_selected: bool = False
    accepted_kinds: SiteSelectionAcceptedKinds = "stopping_sites"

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
    if (
        not request.allow_already_selected
        and record.source_key
        and record.source_key in request.on_page
    ):
        return ON_PAGE_REASON
    is_ts = record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
    if request.accepted_kinds == "stopping_sites" and is_ts:
        return TRANSITION_STATE_NOT_ACCEPTED_REASON
    if request.accepted_kinds == "transition_states" and not is_ts:
        return STOPPING_SITE_NOT_ACCEPTED_REASON
    if not request.allow_unrelaxed:
        if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            return NEEDS_RELAXED_STRUCTURE_REASON
        if is_ts and record.grouping.get("ts_stage") != "relaxed":
            return NEEDS_RELAXED_STRUCTURE_REASON
    return request.reason(record)


def preselected_sites(
    document: ProjectDocument | None,
    rows: Sequence[SiteBrowserRow],
    request: SiteSelectionRequest,
) -> list[UUID]:
    """Return the sites that start chosen: with ``many``, every pinned site not yet on the page.

    Sites already listed in ``request.on_page`` start unticked even when
    ``request.allow_already_selected`` lets the user tick them again. A site
    whose source key an earlier one already carries is left out.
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
            or (record.source_key and record.source_key in request.on_page)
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
    eligible relaxed site (or opt-in unrelaxed transition state when
    ``include_unrelaxed_transition_states=True``) cannot be started from. The
    eligible sites are read once, and again on :meth:`refresh`, so a relaxation
    that completes while the catalogue is open makes its site usable there.
    """

    def __init__(
        self,
        document: ProjectDocument | None,
        *,
        include_unrelaxed_transition_states: bool = False,
    ) -> None:
        self._document = document
        self._include_unrelaxed_ts = include_unrelaxed_transition_states
        self._eligible: set[str] = set()
        self.refresh()

    def refresh(self) -> None:
        """Read the eligible sites again."""

        candidates: Sequence[PhononSourceCandidate] = (
            eligible_phonon_source_candidates(
                self._document, include_unrelaxed_transition_states=True
            )
            if self._include_unrelaxed_ts
            else eligible_quantum_source_candidates(self._document)
        )
        self._eligible = {candidate.key for candidate in candidates}

    def __call__(self, record: StoppingSite) -> str:
        if record.stale_reason:
            return record.stale_reason
        if not record.source_key or record.source_key not in self._eligible:
            return NOT_ELIGIBLE_REASON
        return ""


def relaxed_site_selection_reason(
    document: ProjectDocument | None,
    *,
    include_unrelaxed_transition_states: bool = False,
) -> RelaxedSiteReason:
    """Return why Hyperfine Coupling or Quantum Corrections cannot use a site (:class:`RelaxedSiteReason`)."""

    return RelaxedSiteReason(
        document,
        include_unrelaxed_transition_states=include_unrelaxed_transition_states,
    )


# --- transition-state creation, promotion, ridge nudge, reclassification ------


@dataclass(frozen=True, slots=True)
class SiteKindChangeOutcome:
    """Outcome of reclassifying a site between stopping-site and transition-state pools."""

    site_id: UUID
    previous_kind: SiteKind
    target_kind: SiteKind
    changed: bool
    detached_workspace_ids: tuple[UUID, ...] = ()
    cleared_pin_charges: tuple[str, ...] = ()
    marked_stale_rows: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SiteKindChangePreview:
    """Dry-run impact preview of reclassifying a site between stopping-site and transition-state pools.

    ``detached_workspace_names`` names the workspaces of ``detached_workspace_ids``;
    ``sibling_site_names`` names each other site of the groupings cleared
    (``cleared_grouped_workspace_names``), one entry a site, equal names included;
    each becomes an ungrouped relaxation and keeps its record, notes and any custom
    name. ``affected_unsubmitted_rows`` are
    ``"<page>:<row key>"`` for each unsubmitted downstream row marked stale.
    ``endpoint_hop_keys`` are the Energy Barriers hops with the site as an endpoint,
    with or without an NEB job; empty for a change to a stopping site. Which of them
    read stale afterwards is the Energy Barriers page's rule
    (``energy_barrier_hops.energy_barrier_hop_stale_reason``).
    """

    site_id: UUID
    previous_kind: SiteKind
    target_kind: SiteKind
    can_change: bool
    reason: str = ""
    detached_workspace_ids: tuple[UUID, ...] = ()
    cleared_grouped_workspace_names: tuple[str, ...] = ()
    cleared_pin_charges: tuple[str, ...] = ()
    affected_unsubmitted_rows: tuple[str, ...] = ()
    detached_workspace_names: tuple[str, ...] = ()
    sibling_site_names: tuple[str, ...] = ()
    endpoint_hop_keys: tuple[str, ...] = ()


@dataclass(slots=True)
class _SiteMutationSnapshot:
    """Full snapshot of every mutable document slice touched by site mutations or reconciliation."""

    structures: dict[UUID, Structure]
    sites: dict[UUID, MuonSite]
    stopping_sites: dict[UUID, StoppingSite]
    analysis_workspaces: dict[UUID, RelaxationAnalysisWorkspace]
    muon_sites_summary: Any
    magnetic_field_rows: Any
    calculations: dict[UUID, CalculationDefinition]
    ui_state: dict[str, Any]
    provenance_len: int


def _snapshot_site_mutation_state(document: ProjectDocument) -> _SiteMutationSnapshot:
    return _SiteMutationSnapshot(
        structures=copy.deepcopy(document.structures),
        sites=copy.deepcopy(document.sites),
        stopping_sites=copy.deepcopy(document.stopping_sites),
        analysis_workspaces=copy.deepcopy(document.analysis_workspaces),
        muon_sites_summary=copy.deepcopy(document.project.muon_sites_summary),
        magnetic_field_rows=copy.deepcopy(document.magnetic_field_rows),
        calculations=copy.deepcopy(document.calculations),
        ui_state=copy.deepcopy(document.ui_state),
        provenance_len=len(document.provenance),
    )


def _restore_site_mutation_state(
    document: ProjectDocument, snapshot: _SiteMutationSnapshot
) -> None:
    document.structures = snapshot.structures
    document.sites = snapshot.sites
    document.stopping_sites = snapshot.stopping_sites
    document.analysis_workspaces = snapshot.analysis_workspaces
    document.project.muon_sites_summary = snapshot.muon_sites_summary
    document.magnetic_field_rows = snapshot.magnetic_field_rows
    document.calculations = snapshot.calculations
    document.ui_state = snapshot.ui_state
    del document.provenance[snapshot.provenance_len :]


#: The siblings of a site being reclassified as a transition state: they keep their
#: custom names and notes when they become ungrouped relaxations.
_KEEP_SIBLING_ANNOTATIONS: ContextVar[frozenset[UUID]] = ContextVar(
    "_KEEP_SIBLING_ANNOTATIONS", default=frozenset()
)

#: Set while a change is tried on a copy of a project: nothing is written to disk.
_TRYING_ON_A_COPY: ContextVar[bool] = ContextVar("_TRYING_ON_A_COPY", default=False)


def _record_site_provenance(document: ProjectDocument, record: ProvenanceRecord) -> None:
    if (
        not _TRYING_ON_A_COPY.get()
        and document.project_root is not None
        and (document.project_root / "project.json").is_file()
    ):
        append_provenance(document, record)
        return
    document.provenance.append(record)


def _next_transition_state_label(document: ProjectDocument, prefix: str = "ts") -> str:
    existing = {site.label.strip() for site in document.sites.values() if site.label.strip()}
    index = 1
    while f"{prefix}_{index}" in existing:
        index += 1
    return f"{prefix}_{index}"


def _detect_supercell_matrix(
    host: Structure | None, structure: Structure
) -> list[list[int]] | None:
    if host is None or not host.lattice_vectors or not structure.lattice_vectors:
        return None
    host_lat = np.asarray(host.lattice_vectors, dtype=float)
    struct_lat = np.asarray(structure.lattice_vectors, dtype=float)
    if host_lat.shape != (3, 3) or struct_lat.shape != (3, 3):
        return None
    if abs(float(np.linalg.det(host_lat))) < 1e-12:
        return None
    matrix = np.rint(struct_lat @ np.linalg.inv(host_lat)).astype(int)
    if abs(int(round(float(np.linalg.det(matrix))))) < 1:
        return None
    if not np.allclose(matrix @ host_lat, struct_lat, atol=1e-4):
        return None
    return [[int(value) for value in row] for row in matrix.tolist()]


def _energy_barrier_submitted_path_keys(document: ProjectDocument) -> set[str]:
    """Return every Energy Barriers path key that already binds a job in the project."""

    submitted: set[str] = set()
    for definition in document.calculations.values():
        if definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS:
            continue
        mapping = definition.parameters.get("job_ids_by_label")
        if not isinstance(mapping, Mapping):
            continue
        for key, raw_job_id in mapping.items():
            job_id = uuid_or_none(raw_job_id)
            if job_id is not None and job_id in document.jobs:
                submitted.add(str(key).strip())
    return submitted


def _magnetic_row_has_completed_result(document: ProjectDocument, row_id: UUID) -> bool:
    owner = magnetic_field_row_owner(row_id)
    for result in document.results.values():
        if isinstance(result.data, Mapping) and result.data.get("owner") == owner:
            return True
    return False


def _resolve_record_muon_site(document: ProjectDocument, record: StoppingSite) -> MuonSite | None:
    if record.representative_site_id is not None:
        site = document.sites.get(record.representative_site_id)
        if site is not None:
            return site
    if record.source_key:
        raw_site_id = record.source_key.partition(":")[0]
        site_id = uuid_or_none(raw_site_id)
        if site_id is not None and site_id in document.sites:
            return document.sites[site_id]
    if record.representative_job_id is not None:
        latest = latest_runs_by_job(document)
        run = latest.get(record.representative_job_id)
        if run is not None:
            for site in document.sites.values():
                if site.relaxation_run_id == run.id:
                    return site
    return None


@dataclass(frozen=True, slots=True)
class _KindChangeResolution:
    record: StoppingSite
    previous_kind: SiteKind
    muon_site: MuonSite
    charge_state: str
    relaxed_candidate: QuantumSourceCandidate | None
    detach_job_ids: frozenset[UUID]
    source_key: str
    submitted_barrier_keys: frozenset[str]


def _resolve_kind_change(
    document: ProjectDocument,
    stopping_site_id: UUID,
    target_kind: SiteKind,
) -> tuple[_KindChangeResolution | None, str]:
    """Validate and resolve inputs shared by preview and execution of site reclassification."""

    if target_kind not in (SITE_KIND_STOPPING_SITE, SITE_KIND_TRANSITION_STATE):
        return (
            None,
            f"Unsupported target site kind {target_kind!r}; expected "
            f"{SITE_KIND_STOPPING_SITE!r} or {SITE_KIND_TRANSITION_STATE!r}.",
        )
    record = document.stopping_sites.get(stopping_site_id)
    if record is None:
        return None, f"Stopping site {stopping_site_id} was not found."
    if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
        return None, "UEP electrostatic-potential minima cannot be reclassified."
    if record.stale_reason in _ORPHAN_REASONS:
        return None, "Stale orphaned site records cannot be reclassified."

    previous_kind: SiteKind = (
        SITE_KIND_TRANSITION_STATE
        if record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        else SITE_KIND_STOPPING_SITE
    )
    if previous_kind == target_kind:
        return (
            _KindChangeResolution(
                record=record,
                previous_kind=previous_kind,
                muon_site=MuonSite(),
                charge_state=record.charge_state or POSITIVE_MUON_CHARGE_STATE,
                relaxed_candidate=None,
                detach_job_ids=frozenset(),
                source_key=record.source_key,
                submitted_barrier_keys=frozenset(),
            ),
            "",
        )

    muon_site = _resolve_record_muon_site(document, record)
    if muon_site is None:
        return None, "This site has no underlying muon site record to reclassify."

    rep_job = (
        document.jobs.get(record.representative_job_id)
        if record.representative_job_id is not None
        else None
    )
    charge_state = (
        canonical_charge_state(record.charge_state)
        or charge_state_for_job(rep_job)
        or site_key_charge_state(document, muon_site)
        or POSITIVE_MUON_CHARGE_STATE
    )

    relaxed_candidate: QuantumSourceCandidate | None = None
    for cand in eligible_quantum_source_candidates(document):
        if cand.site.id == muon_site.id and charge_state_for_job(cand.job) == charge_state:
            relaxed_candidate = cand
            break

    if target_kind == SITE_KIND_STOPPING_SITE and relaxed_candidate is None:
        return (
            None,
            "An unrelaxed transition state must be structurally relaxed before "
            "reclassifying it as a stopping site.",
        )

    detach_job_ids: set[UUID] = set()
    if record.representative_job_id is not None:
        detach_job_ids.add(record.representative_job_id)
    if relaxed_candidate is not None:
        detach_job_ids.add(relaxed_candidate.job.id)
    charge_row_job = (
        site_charge_state_relaxation_jobs(document).get(muon_site.id, {}).get(charge_state)
    )
    if charge_row_job is not None:
        detach_job_ids.add(charge_row_job.id)

    source_key = (
        relaxed_candidate.key
        if relaxed_candidate is not None
        else (record.source_key or site_source_key_for_charge(document, muon_site, charge_state))
    )
    submitted_barrier_keys = frozenset(_energy_barrier_submitted_path_keys(document))
    return (
        _KindChangeResolution(
            record=record,
            previous_kind=previous_kind,
            muon_site=muon_site,
            charge_state=charge_state,
            relaxed_candidate=relaxed_candidate,
            detach_job_ids=frozenset(detach_job_ids),
            source_key=source_key,
            submitted_barrier_keys=submitted_barrier_keys,
        ),
        "",
    )


def _barrier_source_uses_endpoint(
    source: Mapping[str, object],
    *,
    detach_job_ids: Collection[UUID],
    muon_site_id: UUID,
    charge_state: str,
) -> bool:
    src_charge = canonical_charge_state(str(source.get("charge_state") or "")) or None
    return (
        uuid_or_none(source.get("reactant_job_id")) in detach_job_ids
        or uuid_or_none(source.get("product_job_id")) in detach_job_ids
        or (
            (src_charge is None or src_charge == charge_state)
            and (
                uuid_or_none(source.get("reactant_site_id")) == muon_site_id
                or uuid_or_none(source.get("product_site_id")) == muon_site_id
            )
        )
    )


def preview_stopping_site_kind_change(
    document: ProjectDocument,
    stopping_site_id: UUID,
    target_kind: SiteKind,
) -> SiteKindChangePreview:
    """Preview the workspaces, summary pins, and unsubmitted rows affected by reclassification.

    Uses the exact same preconditions, workspace matching, pin matching, and
    deduplicated downstream-row rules as :func:`set_stopping_site_kind` without
    mutating ``document``.
    """

    record = document.stopping_sites.get(stopping_site_id)
    previous_kind: SiteKind = (
        SITE_KIND_TRANSITION_STATE
        if record is not None and record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        else SITE_KIND_STOPPING_SITE
    )
    resolved, error = _resolve_kind_change(document, stopping_site_id, target_kind)
    if resolved is None:
        return SiteKindChangePreview(
            site_id=stopping_site_id,
            previous_kind=previous_kind,
            target_kind=target_kind,
            can_change=False,
            reason=error,
        )
    if resolved.previous_kind == target_kind:
        return SiteKindChangePreview(
            site_id=resolved.record.id,
            previous_kind=resolved.previous_kind,
            target_kind=target_kind,
            can_change=False,
        )

    detached_workspace_ids: list[UUID] = []
    detached_workspace_names: list[str] = []
    cleared_grouped_workspace_names: list[str] = []
    sibling_site_names: list[str] = []
    cleared_pin_charges: list[str] = []
    affected_rows: list[str] = []
    endpoint_hops: list[str] = []

    if target_kind == SITE_KIND_TRANSITION_STATE:
        for workspace in document.analysis_workspaces.values():
            has_job = bool(resolved.detach_job_ids & set(workspace.job_ids))
            is_owner_workspace = workspace.id == resolved.record.workspace_id
            if not has_job and not is_owner_workspace:
                continue
            detached_workspace_ids.append(workspace.id)
            detached_workspace_names.append(workspace.name.strip() or "Analysis")
            if _workspace_result(workspace) is not None:
                cleared_grouped_workspace_names.append(workspace.name.strip() or "Analysis")
                # The sibling cluster sites whose grouping is cleared with this one's.
                sibling_site_names.extend(
                    other.name
                    for other in stopping_sites(document, all_hosts=True)
                    if other.id != resolved.record.id
                    and other.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
                    and other.workspace_id == workspace.id
                    and not other.stale_reason
                )

        detached_set = set(detached_workspace_ids)
        if detached_set:
            for pin_charge, pin_payload in muon_sites_summary_snapshots(document).items():
                if not isinstance(pin_payload, Mapping):
                    continue
                if uuid_or_none(pin_payload.get("workspace_id")) in detached_set:
                    cleared_pin_charges.append(str(pin_charge))

        for definition in document.calculations.values():
            if definition.workflow_stage != WorkflowStage.HYPERFINE_COUPLING:
                continue
            with_job = relaxed_site_job_keys(document, definition)
            if (
                resolved.source_key in relaxed_site_row_keys(document, definition)
                and resolved.source_key not in with_job
            ):
                affected_rows.append(f"hyperfine_coupling:{resolved.source_key}")

        for row in document.magnetic_field_rows.values():
            if row.stopping_site_id != resolved.record.id:
                continue
            if _magnetic_row_has_completed_result(document, row.id):
                continue
            affected_rows.append(f"magnetic_fields:{row.id}")

        for source_list in energy_barrier_mutable_source_lists(document):
            for source in source_list:
                if not isinstance(source, dict):
                    continue
                path_key = str(source.get("key", "")).strip()
                if path_key and _barrier_source_uses_endpoint(
                    source,
                    detach_job_ids=resolved.detach_job_ids,
                    muon_site_id=resolved.muon_site.id,
                    charge_state=resolved.charge_state,
                ):
                    endpoint_hops.append(path_key)
                    if path_key not in resolved.submitted_barrier_keys:
                        affected_rows.append(f"energy_barriers:{path_key}")
    else:
        for source_list in energy_barrier_mutable_source_lists(document):
            for source in source_list:
                if not isinstance(source, dict):
                    continue
                path_key = str(source.get("key", "")).strip()
                if path_key and (
                    uuid_or_none(source.get("saddle_site_id")) == resolved.record.id
                    or str(source.get("saddle_source_key") or "").strip() == resolved.source_key
                ):
                    if path_key not in resolved.submitted_barrier_keys:
                        affected_rows.append(f"energy_barriers_saddle:{path_key}")
        for row_settings in _energy_barrier_row_settings_mappings(document):
            for raw_path_key, entry in row_settings.items():
                if not isinstance(entry, dict):
                    continue
                path_key = str(raw_path_key).strip()
                if path_key and (
                    uuid_or_none(entry.get("saddle_site_id")) == resolved.record.id
                    or str(entry.get("saddle_source_key") or "").strip() == resolved.source_key
                ):
                    if path_key not in resolved.submitted_barrier_keys:
                        affected_rows.append(f"energy_barriers_saddle:{path_key}")

    return SiteKindChangePreview(
        site_id=resolved.record.id,
        previous_kind=resolved.previous_kind,
        target_kind=target_kind,
        can_change=True,
        detached_workspace_ids=tuple(detached_workspace_ids),
        cleared_grouped_workspace_names=tuple(cleared_grouped_workspace_names),
        cleared_pin_charges=tuple(cleared_pin_charges),
        affected_unsubmitted_rows=tuple(dict.fromkeys(affected_rows)),
        detached_workspace_names=tuple(detached_workspace_names),
        sibling_site_names=tuple(sibling_site_names),
        endpoint_hop_keys=tuple(dict.fromkeys(endpoint_hops)),
    )


def simulated_stopping_site_kind_change(
    document: ProjectDocument,
    stopping_site_id: UUID,
    target_kind: SiteKind,
) -> tuple[ProjectDocument, SiteKindChangeOutcome]:
    """Apply :func:`set_stopping_site_kind` to a copy of ``document``; ``document`` is unchanged.

    The copy owns its own records, workspaces, definitions, rows, sites, pins,
    page state and provenance, everything the change writes; structures, jobs,
    runs and results are shared and only read. Nothing is written to disk: the
    provenance record stays on the copy. Comparing the copy with ``document``
    says what the change would really do.
    """

    trial = replace(
        document,
        project=copy.deepcopy(document.project),
        sites=copy.deepcopy(document.sites),
        calculations=copy.deepcopy(document.calculations),
        analysis_workspaces=copy.deepcopy(document.analysis_workspaces),
        stopping_sites=copy.deepcopy(document.stopping_sites),
        magnetic_field_rows=copy.deepcopy(document.magnetic_field_rows),
        ui_state=copy.deepcopy(document.ui_state),
        provenance=list(document.provenance),
        integrity_warnings=list(document.integrity_warnings),
    )
    token = _TRYING_ON_A_COPY.set(True)
    try:
        return trial, set_stopping_site_kind(trial, stopping_site_id, target_kind)
    finally:
        _TRYING_ON_A_COPY.reset(token)


def set_stopping_site_kind(
    document: ProjectDocument,
    stopping_site_id: UUID,
    target_kind: SiteKind,
) -> SiteKindChangeOutcome:
    """Transactionally reclassify a site between ``"stopping_site"`` and ``"transition_state"``.

    Preserves the :class:`StoppingSite` UUID, custom name, and notes across
    pools. When moving to ``"transition_state"``, detaches the site's
    relaxation from grouped workspaces and summary pins; each live sibling of a
    grouping it clears becomes an ungrouped relaxation keeping its record, as on
    any route, and, here only, its custom name and notes too. It marks incompatible unsubmitted downstream
    rows stale without disturbing completed historical results. Guarantees
    idempotent reconciliation across repeated :func:`reconcile_stopping_sites`
    passes and save/load cycles.
    """

    resolved, error = _resolve_kind_change(document, stopping_site_id, target_kind)
    if resolved is None:
        raise ValueError(error)
    record = resolved.record
    previous_kind = resolved.previous_kind
    if previous_kind == target_kind:
        return SiteKindChangeOutcome(
            site_id=record.id,
            previous_kind=previous_kind,
            target_kind=target_kind,
            changed=False,
        )

    muon_site = resolved.muon_site
    charge_state = resolved.charge_state
    relaxed_candidate = resolved.relaxed_candidate
    detach_job_ids = set(resolved.detach_job_ids)
    source_key = resolved.source_key
    submitted_barrier_keys = set(resolved.submitted_barrier_keys)

    # Snapshot every mutable slice (including reconciliation-owned state) for transactional rollback.
    snapshot = _snapshot_site_mutation_state(document)

    try:
        key_charge = site_key_charge_state(document, muon_site)
        if key_charge is None:
            muon_site.properties[SITE_KEY_CHARGE_STATE_PROPERTY] = charge_state
        set_site_kind_for_charge(muon_site, charge_state, target_kind)

        detached_workspace_ids: list[UUID] = []
        cleared_pin_charges: list[str] = []
        marked_stale_rows: list[str] = []

        if target_kind == SITE_KIND_TRANSITION_STATE:
            cleared_workspace_ids: list[UUID] = []
            for workspace in document.analysis_workspaces.values():
                has_job = bool(detach_job_ids & set(workspace.job_ids))
                is_owner_workspace = workspace.id == record.workspace_id
                if not has_job and not is_owner_workspace:
                    continue
                if _workspace_result(workspace) is not None:
                    # Capture sibling cluster custom annotations before clearing grouping.
                    sibling_annotations: list[dict[str, Any]] = []
                    for other in document.stopping_sites.values():
                        if (
                            other.id == record.id
                            or other.origin_kind != STOPPING_SITE_CLUSTER_ORIGIN
                            or other.workspace_id != workspace.id
                        ):
                            continue
                        entry = _preserved_annotation_from_record(other)
                        if entry is None:
                            continue
                        remaining_members = [
                            jid
                            for jid in entry.get("member_job_ids", [])
                            if uuid_or_none(jid) not in detach_job_ids
                        ]
                        if remaining_members:
                            entry["member_job_ids"] = remaining_members
                            if uuid_or_none(entry.get("representative_job_id")) in detach_job_ids:
                                entry["representative_job_id"] = remaining_members[0]
                            sibling_annotations.append(entry)
                    existing_preserved = [
                        entry
                        for entry in decode_preserved_site_annotations(
                            workspace.preserved_site_annotations
                        )
                        if uuid_or_none(entry.get("site_id")) != record.id
                        and uuid_or_none(entry.get("representative_job_id")) not in detach_job_ids
                    ]
                    merged_by_id = {
                        str(entry["site_id"]): entry
                        for entry in (*existing_preserved, *sibling_annotations)
                        if entry.get("site_id")
                    }
                    workspace.preserved_site_annotations = [
                        merged_by_id[key] for key in sorted(merged_by_id)
                    ]
                    workspace.clustering = cleared_clustering_state(workspace.clustering)
                    cleared_workspace_ids.append(workspace.id)
                else:
                    workspace.preserved_site_annotations = [
                        entry
                        for entry in decode_preserved_site_annotations(
                            workspace.preserved_site_annotations
                        )
                        if uuid_or_none(entry.get("site_id")) != record.id
                        and uuid_or_none(entry.get("representative_job_id")) not in detach_job_ids
                    ]
                workspace.job_ids = [jid for jid in workspace.job_ids if jid not in detach_job_ids]
                detached_workspace_ids.append(workspace.id)

            cleared = set(cleared_workspace_ids)
            sibling_ids = frozenset(
                other.id
                for other in document.stopping_sites.values()
                if other.id != record.id
                and other.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
                and other.workspace_id in cleared
            )

            detached_set = set(detached_workspace_ids)
            if detached_set:
                pins = dict(muon_sites_summary_snapshots(document))
                for pin_charge, pin_payload in list(pins.items()):
                    if not isinstance(pin_payload, Mapping):
                        continue
                    if uuid_or_none(pin_payload.get("workspace_id")) in detached_set:
                        pins.pop(pin_charge, None)
                        cleared_pin_charges.append(str(pin_charge))
                if cleared_pin_charges:
                    document.project.muon_sites_summary = pins

            # Pre-migrate record in place so UUID, custom name, and notes survive reconcile.
            record.origin_kind = STOPPING_SITE_TRANSITION_STATE_ORIGIN
            record.workspace_id = None
            record.cluster_index = None
            record.pinned = False
            record.stale_reason = ""
            record.representative_site_id = muon_site.id
            record.source_key = source_key

            # Record incompatible unsubmitted Hyperfine Coupling rows.
            for definition in document.calculations.values():
                if definition.workflow_stage != WorkflowStage.HYPERFINE_COUPLING:
                    continue
                with_job = relaxed_site_job_keys(document, definition)
                if (
                    source_key in relaxed_site_row_keys(document, definition)
                    and source_key not in with_job
                ):
                    marked_stale_rows.append(f"hyperfine_coupling:{source_key}")

            # Mark incompatible unsubmitted Magnetic Fields rows while preserving completed ones.
            for row in document.magnetic_field_rows.values():
                if row.stopping_site_id != record.id:
                    continue
                if _magnetic_row_has_completed_result(document, row.id):
                    continue
                row.last_error = STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
                marked_stale_rows.append(f"magnetic_fields:{row.id}")

            # Mark incompatible unsubmitted Energy Barriers endpoint rows while preserving completed NEB.
            for source_list in energy_barrier_mutable_source_lists(document):
                for source in source_list:
                    if not isinstance(source, dict):
                        continue
                    path_key = str(source.get("key", "")).strip()
                    if path_key in submitted_barrier_keys:
                        continue
                    uses_endpoint = _barrier_source_uses_endpoint(
                        source,
                        detach_job_ids=detach_job_ids,
                        muon_site_id=muon_site.id,
                        charge_state=charge_state,
                    )
                    if uses_endpoint:
                        # A reason already there (a hop regeneration left out) stays, so
                        # reclassifying the site back cannot clear it.
                        if not str(source.get("stale_reason") or "").strip():
                            source["stale_reason"] = STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
                        if path_key:
                            marked_stale_rows.append(f"energy_barriers:{path_key}")
                    # If this path linked the site as a saddle and previously marked it stale, clear it.
                    if source.get(
                        "saddle_stale_reason"
                    ) == STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON and (
                        uuid_or_none(source.get("saddle_site_id")) == record.id
                        or str(source.get("saddle_source_key") or "").strip() == source_key
                    ):
                        source.pop("saddle_stale_reason", None)
            for row_settings in _energy_barrier_row_settings_mappings(document):
                for entry in row_settings.values():
                    if not isinstance(entry, dict):
                        continue
                    if entry.get(
                        "saddle_stale_reason"
                    ) == STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON and (
                        uuid_or_none(entry.get("saddle_site_id")) == record.id
                        or str(entry.get("saddle_source_key") or "").strip() == source_key
                    ):
                        entry.pop("saddle_stale_reason", None)
        else:
            sibling_ids = frozenset()
            cleared_workspace_ids = []
            # Reclassifying transition_state -> stopping_site (requires relaxed_candidate).
            assert relaxed_candidate is not None
            record.origin_kind = STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
            record.workspace_id = None
            record.cluster_index = None
            record.pinned = False
            record.stale_reason = ""
            record.grouping = {}
            record.representative_site_id = muon_site.id
            record.representative_job_id = relaxed_candidate.job.id
            record.source_key = relaxed_candidate.key

            # Mark incompatible unsubmitted Energy Barriers saddle links stale.
            for source_list in energy_barrier_mutable_source_lists(document):
                for source in source_list:
                    if not isinstance(source, dict):
                        continue
                    path_key = str(source.get("key", "")).strip()
                    if path_key not in submitted_barrier_keys and (
                        uuid_or_none(source.get("saddle_site_id")) == record.id
                        or str(source.get("saddle_source_key") or "").strip() == source_key
                    ):
                        source["saddle_stale_reason"] = STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON
                        if path_key:
                            marked_stale_rows.append(f"energy_barriers_saddle:{path_key}")
                    if source.get("stale_reason") == STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON:
                        r_id = uuid_or_none(source.get("reactant_site_id"))
                        p_id = uuid_or_none(source.get("product_site_id"))
                        src_charge = (
                            canonical_charge_state(str(source.get("charge_state") or ""))
                            or charge_state
                        )
                        r_site = document.sites.get(r_id) if r_id is not None else None
                        p_site = document.sites.get(p_id) if p_id is not None else None
                        if (
                            r_site is None or not is_transition_state_for_charge(r_site, src_charge)
                        ) and (
                            p_site is None or not is_transition_state_for_charge(p_site, src_charge)
                        ):
                            source.pop("stale_reason", None)
            for row_settings in _energy_barrier_row_settings_mappings(document):
                for raw_path_key, entry in row_settings.items():
                    if not isinstance(entry, dict):
                        continue
                    path_key = str(raw_path_key).strip()
                    if path_key in submitted_barrier_keys:
                        continue
                    if (
                        uuid_or_none(entry.get("saddle_site_id")) == record.id
                        or str(entry.get("saddle_source_key") or "").strip() == source_key
                    ):
                        entry["saddle_stale_reason"] = STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON
                        if path_key:
                            marked_stale_rows.append(f"energy_barriers_saddle:{path_key}")

            # Clear reclassification error on Magnetic Fields rows for this site.
            for row in document.magnetic_field_rows.values():
                if (
                    row.stopping_site_id == record.id
                    and row.last_error == STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
                ):
                    row.last_error = ""

        token = _KEEP_SIBLING_ANNOTATIONS.set(sibling_ids)
        try:
            reconcile_stopping_sites(document)
        finally:
            _KEEP_SIBLING_ANNOTATIONS.reset(token)
        # A sibling that kept its custom name and notes carries them itself: its
        # analysis no longer remembers them, so an edit to them is the one that stays.
        ungrouped_siblings = {
            site_id
            for site_id in sibling_ids
            if (kept := document.stopping_sites.get(site_id)) is not None
            and kept.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        }
        if ungrouped_siblings:
            for workspace_id in set(cleared_workspace_ids):
                workspace = document.analysis_workspaces.get(workspace_id)
                if workspace is None:
                    continue
                kept_entries = [
                    entry
                    for entry in workspace.preserved_site_annotations
                    if not _carries_annotation(
                        document.stopping_sites.get(uuid_or_none(entry.get("site_id"))),  # type: ignore[arg-type]
                        entry,
                    )
                    or uuid_or_none(entry.get("site_id")) not in ungrouped_siblings
                ]
                if len(kept_entries) != len(workspace.preserved_site_annotations):
                    workspace.preserved_site_annotations = kept_entries
        reconciled = document.stopping_sites.get(record.id)
        if reconciled is None:
            raise RuntimeError(
                f"Reclassification lost stopping-site record {record.id} during reconciliation."
            )

        _record_site_provenance(
            document,
            ProvenanceRecord(
                action="reclassify_stopping_site",
                workflow_stage=WorkflowStage.SITE_ANALYSIS,
                parameters={
                    "stopping_site_id": str(reconciled.id),
                    "site_name": reconciled.name,
                    "charge_state": charge_state,
                    "previous_kind": previous_kind,
                    "target_kind": target_kind,
                    "detached_workspaces": len(detached_workspace_ids),
                    "marked_stale_rows": len(marked_stale_rows),
                },
            ),
        )
        return SiteKindChangeOutcome(
            site_id=reconciled.id,
            previous_kind=previous_kind,
            target_kind=target_kind,
            changed=True,
            detached_workspace_ids=tuple(detached_workspace_ids),
            cleared_pin_charges=tuple(cleared_pin_charges),
            marked_stale_rows=tuple(dict.fromkeys(marked_stale_rows)),
        )
    except Exception:
        _restore_site_mutation_state(document, snapshot)
        raise


def _validate_integer_supercell_matrix(
    supercell_matrix: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Validate an integer 3x3 supercell matrix with positive determinant."""

    if not isinstance(supercell_matrix, Sequence) or isinstance(supercell_matrix, (str, bytes)):
        raise ValueError("Supercell matrix must be a 3x3 sequence of integers.")
    rows: list[list[int]] = []
    for row in supercell_matrix:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise ValueError("Supercell matrix must be a 3x3 sequence of integers.")
        parsed_row: list[int] = []
        for value in row:
            if isinstance(value, bool):
                raise ValueError("Supercell matrix entries must be integers, not booleans.")
            try:
                as_int = int(value)
                as_float = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("Supercell matrix entries must be finite integers.") from exc
            if not math.isfinite(as_float) or as_float != float(as_int):
                raise ValueError("Supercell matrix entries must be exact integers.")
            parsed_row.append(as_int)
        rows.append(parsed_row)
    normalized = normalize_supercell_matrix(rows)
    return [[int(value) for value in row] for row in normalized.tolist()]


def _create_transition_state_site_core(
    document: ProjectDocument,
    fractional_position: Sequence[float],
    *,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    label: str = "",
    name: str = "",
    notes: str = "",
    origin: str = "manual",
    host_structure_id: UUID | None = None,
    seed_structure_id: UUID | None = None,
    supercell_matrix: Sequence[Sequence[int]] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[MuonSite, StoppingSite, str, dict[str, Any]]:
    coords = float_triplet_or_none(fractional_position)
    if coords is None or not all(math.isfinite(value) for value in coords):
        raise ValueError("Transition-state fractional position must be three finite numbers.")
    canonical_charge = canonical_charge_state(charge_state)
    if canonical_charge not in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        raise ValueError(f"Unsupported muon charge state {charge_state!r}.")
    validated_matrix = (
        _validate_integer_supercell_matrix(supercell_matrix)
        if supercell_matrix is not None
        else None
    )

    wrapped = wrap_fractional(coords)
    position_list = [float(wrapped[0]), float(wrapped[1]), float(wrapped[2])]
    host_id = host_structure_id or document.project.host_structure_id
    site_label = label.strip() or _next_transition_state_label(document)

    ts_meta: dict[str, Any] = {
        "origin": str(origin or "manual").strip() or "manual",
        "seed_site_fractional": list(position_list),
    }
    if seed_structure_id is not None:
        ts_meta["seed_structure_id"] = str(seed_structure_id)
    if validated_matrix is not None:
        ts_meta["supercell_matrix"] = validated_matrix
    if metadata:
        for meta_key, meta_val in metadata.items():
            if meta_key not in ts_meta:
                ts_meta[str(meta_key)] = to_jsonable(meta_val)

    generation_method = (
        origin if origin in ("symmetry_locus", "neb_peak", "ridge_nudge") else "transition_state"
    )
    host = document.structures.get(host_id) if host_id is not None else None
    initial_cart = [0.0, 0.0, 0.0]
    if host is not None and host.lattice_vectors:
        lat = np.asarray(host.lattice_vectors, dtype=float)
        if lat.shape == (3, 3):
            initial_cart = [
                float(value) for value in (np.asarray(position_list, dtype=float) @ lat).tolist()
            ]
    site = MuonSite(
        label=site_label,
        source_structure_id=host_id,
        initial_fractional_position=list(position_list),
        initial_cartesian_position=initial_cart,
        generation_method=generation_method,
        status="generated",
        properties={
            SITE_KEY_CHARGE_STATE_PROPERTY: canonical_charge,
            SITE_KINDS_BY_CHARGE_PROPERTY: {canonical_charge: SITE_KIND_TRANSITION_STATE},
            "transition_state": ts_meta,
        },
    )
    document.sites[site.id] = site
    reconcile_stopping_sites(document)
    record = stopping_site_by_key(document, str(site.id))
    if record is None:
        raise RuntimeError(f"Failed to reconcile transition-state site {site.id}.")
    if name.strip():
        record.name = name.strip()
        record.name_is_custom = True
    if notes:
        record.notes = str(notes)
    return site, record, canonical_charge, ts_meta


def create_transition_state_site(
    document: ProjectDocument,
    fractional_position: Sequence[float],
    *,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    label: str = "",
    name: str = "",
    notes: str = "",
    origin: str = "manual",
    host_structure_id: UUID | None = None,
    seed_structure_id: UUID | None = None,
    supercell_matrix: Sequence[Sequence[int]] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> StoppingSite:
    """Create and reconcile an unrelaxed transition-state site with stable charge-qualified keying.

    Pre-stamps :data:`SITE_KEY_CHARGE_STATE_PROPERTY` and
    :data:`SITE_KINDS_BY_CHARGE_PROPERTY` so the site's canonical source key
    stays ``str(site.id)`` before, during, and after its first relaxation.
    """

    snapshot = _snapshot_site_mutation_state(document)
    try:
        site, record, canonical_charge, ts_meta = _create_transition_state_site_core(
            document,
            fractional_position,
            charge_state=charge_state,
            label=label,
            name=name,
            notes=notes,
            origin=origin,
            host_structure_id=host_structure_id,
            seed_structure_id=seed_structure_id,
            supercell_matrix=supercell_matrix,
            metadata=metadata,
        )
        _record_site_provenance(
            document,
            ProvenanceRecord(
                action="create_transition_state",
                workflow_stage=WorkflowStage.ENERGY_BARRIERS,
                parameters={
                    "stopping_site_id": str(record.id),
                    "site_id": str(site.id),
                    "site_name": record.name,
                    "charge_state": canonical_charge,
                    "origin": ts_meta["origin"],
                    "wyckoff_label": record.wyckoff_label,
                },
            ),
        )
        return record
    except Exception:
        _restore_site_mutation_state(document, snapshot)
        raise


def _charge_state_from_barrier_source(
    document: ProjectDocument, source: Mapping[str, object]
) -> str | None:
    parsed = canonical_charge_state(str(source.get("charge_state") or ""))
    if parsed in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        return parsed
    for job_field in ("reactant_job_id", "product_job_id"):
        endpoint_job_id = uuid_or_none(source.get(job_field))
        if endpoint_job_id is not None:
            endpoint_charge = charge_state_for_job(document.jobs.get(endpoint_job_id))
            if endpoint_charge in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
                return endpoint_charge
    return None


def _neb_result_charge_state(document: ProjectDocument, result: Result) -> str:
    if isinstance(result.data, Mapping):
        raw = result.data.get("charge_state")
        if isinstance(raw, str):
            parsed = canonical_charge_state(raw)
            if parsed in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
                return parsed
    run = run_for_result(document, result)
    job_id = run.job_id if run is not None else None
    if job_id is not None:
        job_charge = charge_state_for_job(document.jobs.get(job_id))
        if job_charge is not None:
            return job_charge
        matched_keys: list[str] = []
        for definition in document.calculations.values():
            if definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS:
                continue
            mapping = definition.parameters.get("job_ids_by_label")
            if not isinstance(mapping, Mapping):
                continue
            def_keys = [
                str(key).strip()
                for key, raw_id in mapping.items()
                if uuid_or_none(raw_id) == job_id
            ]
            if not def_keys:
                continue
            matched_keys.extend(def_keys)
            config = definition.parameters.get("configuration")
            raw_sources = config.get("sources") if isinstance(config, Mapping) else None
            if isinstance(raw_sources, list):
                key_set = set(def_keys)
                for entry in raw_sources:
                    if isinstance(entry, Mapping) and str(entry.get("key", "")).strip() in key_set:
                        resolved = _charge_state_from_barrier_source(document, entry)
                        if resolved is not None:
                            return resolved
        if matched_keys:
            key_set = set(matched_keys)
            for source in energy_barrier_generated_sources(document):
                if str(source.get("key", "")).strip() in key_set:
                    resolved = _charge_state_from_barrier_source(document, source)
                    if resolved is not None:
                        return resolved
    return POSITIVE_MUON_CHARGE_STATE


def _host_frame_or_mapped_muon_fractional(
    host: Structure | None,
    structure: Structure,
    supercell_matrix: Sequence[Sequence[int]] | None,
) -> tuple[float, float, float] | None:
    """Return the muon's host-cell fractional position, mapping supercell coordinates on fallback.

    The cell's rigid host drift is taken out the Energy Barriers way
    (:func:`mufinder.science.energy_barriers.drift_free_muon_host_fractional`).
    """

    if host is not None:
        try:
            return drift_free_muon_host_fractional(host, structure)
        except (MuonDistortionError, ValueError):
            pass
    muon_super = muon_fractional_position_from_cell(structure)
    if muon_super is None:
        return None
    if supercell_matrix is not None:
        mapped = wrap_fractional(
            np.asarray(muon_super, dtype=float) @ np.asarray(supercell_matrix, dtype=float)
        )
        return (float(mapped[0]), float(mapped[1]), float(mapped[2]))
    wrapped = wrap_fractional(muon_super)
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _converged_climbing_image_record(
    document: ProjectDocument, result: Result, ts_path: str | Path | None, peak_index: int
) -> dict[str, float] | None:
    """What the band's own files say of ``peak_index`` as its converged climbing image.

    ``None`` unless the CASTEP log beside the band shows a converged band climbing
    there. The log is read rather than the job's status, which only says that
    CASTEP finished. The record holds ``force_tolerance_eV_per_A`` when the run's
    ``.param`` gives it.
    """

    try:
        band_path = (
            Path(ts_path)
            if ts_path is not None
            else resolve_result_file(result, BAND_FILE_KEY, document.project_root)
        )
        if band_path is None or (
            parse_converged_climbing_image(band_path.with_suffix(".castep")) != peak_index
        ):
            return None
    except (OSError, ResultFileNotFoundError):
        return None
    # Farms write their own band and log, and share the run's inputs.
    seed = re.sub(r"_farm\d+$", "", band_path.stem)
    try:
        assignments = parse_param_assignments(
            band_path.with_name(f"{seed}.param").read_text(encoding="utf-8"), strict=False
        )
    except (OSError, ValueError):
        return {}
    tolerance = force_tolerance_to_ev_per_a(assignments.get("tssearch_force_tol"))
    return {} if tolerance is None else {"force_tolerance_eV_per_A": tolerance}


def promote_neb_peak_to_transition_state(
    document: ProjectDocument,
    result_or_id: Result | UUID | str,
    *,
    images: Sequence[TransitionStateImage] | None = None,
    ts_path: str | Path | None = None,
    charge_state: str | None = None,
    label: str = "",
    name: str = "",
    notes: str = "",
    host_structure_id: UUID | None = None,
) -> StoppingSite:
    """Promote a strict interior NEB peak from parsed ``.ts`` images into a transition-state site.

    Requires at least three parsed ``.ts`` images with a strict interior energy
    maximum (``0 < i_max < N - 1`` and ``E[i_max] > max(E[0], E[-1])``), commits
    the peak's actual distorted supercell :class:`Structure` into
    ``document.structures``, and rejects endpoint maxima or scalar-only legacy
    NEB results cleanly without mutating ``document``. A peak the run's own log
    shows to be the climbing image of a converged band is recorded as one
    (:func:`~mufinder.services.source_candidates.is_converged_neb_peak`).
    """

    if isinstance(result_or_id, Result):
        result = result_or_id
    else:
        parsed_id = uuid_or_none(result_or_id)
        if parsed_id is None or parsed_id not in document.results:
            raise ValueError(f"NEB result {result_or_id!r} was not found.")
        result = document.results[parsed_id]

    if result.result_type != NUDGED_ELASTIC_BAND_CALC_TYPE:
        raise ValueError(
            f"Expected an NEB result ({NUDGED_ELASTIC_BAND_CALC_TYPE}), got {result.result_type!r}."
        )

    parsed_images: Sequence[TransitionStateImage] | None = images
    if parsed_images is None and ts_path is not None:
        parsed_images = parse_transition_state_file(ts_path).images
    if parsed_images is None and isinstance(result.data, Mapping):
        band_path = resolve_result_file(result, BAND_FILE_KEY, document.project_root)
        if band_path is not None:
            parsed_images = parse_transition_state_file(band_path).images
    if parsed_images is None:
        raise ValueError(
            "Cannot promote an NEB peak from a scalar-only result without parsed `.ts` structures."
        )

    peak_index, peak_image = strict_interior_neb_peak(parsed_images)
    host_id = host_structure_id or document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None

    peak_structure = structure_from_transition_state_image(
        peak_image,
        label=name.strip() or label.strip() or f"NEB peak (image {peak_index})",
        origin="neb_peak",
        parent_structure_id=host_id,
    )
    if "H:mu" not in peak_structure.species:
        raise ValueError("NEB peak image does not contain an H:mu atom.")

    supercell_matrix = _detect_supercell_matrix(host, peak_structure)
    host_frac = _host_frame_or_mapped_muon_fractional(host, peak_structure, supercell_matrix)
    if host_frac is None:
        raise ValueError("Could not determine the muon position from the NEB peak structure.")

    band_charge = _neb_result_charge_state(document, result)
    resolved_charge = (
        canonical_charge_state(charge_state) if charge_state is not None else band_charge
    )
    if resolved_charge not in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        raise ValueError(f"Unsupported muon charge state {charge_state!r}.")

    metadata: dict[str, Any] = {
        "source_neb_result_id": str(result.id),
        "peak_image_index": peak_index,
        "peak_reaction_coordinate": float(peak_image.reaction_coordinate),
        "peak_energy_eV": float(peak_image.energy),
        "image_count": len(parsed_images),
    }
    converged = (
        _converged_climbing_image_record(document, result, ts_path, peak_index)
        if resolved_charge == band_charge
        else None
    )
    if converged is not None:
        metadata[CONVERGED_NEB_PEAK_META] = {
            **converged,
            "charge_state": resolved_charge,
            "geometry_fingerprint": structure_geometry_fingerprint(peak_structure),
        }

    snapshot = _snapshot_site_mutation_state(document)
    try:
        document.structures[peak_structure.id] = peak_structure
        _site, record, _charge, _ts_meta = _create_transition_state_site_core(
            document,
            host_frac,
            charge_state=resolved_charge,
            label=label,
            name=name,
            notes=notes,
            origin="neb_peak",
            host_structure_id=host_id,
            seed_structure_id=peak_structure.id,
            supercell_matrix=supercell_matrix,
            metadata=metadata,
        )
        _record_site_provenance(
            document,
            ProvenanceRecord(
                action="promote_neb_peak",
                workflow_stage=WorkflowStage.ENERGY_BARRIERS,
                parameters={
                    "stopping_site_id": str(record.id),
                    "site_name": record.name,
                    "source_neb_result_id": str(result.id),
                    "peak_image_index": peak_index,
                    "image_count": len(parsed_images),
                    "charge_state": resolved_charge,
                },
            ),
        )
        return record
    except Exception:
        _restore_site_mutation_state(document, snapshot)
        raise


def nudge_transition_state_off_ridge(
    document: ProjectDocument,
    stopping_site_id: UUID,
    *,
    mode_vectors_cartesian: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    hop_tangent_cartesian: Sequence[float] | np.ndarray,
    step_ang: float = 0.1,
    direction_sign: int = 1,
    mode_eigenvalues: Sequence[float] | None = None,
    preferred_direction_cartesian: Sequence[float] | None = None,
    min_transverse_angle_deg: float = 15.0,
    in_place: bool = False,
    label: str = "",
    name: str = "",
    notes: str = "",
) -> StoppingSite:
    """Nudge a ridge / higher-order transition state along a transverse imaginary mode.

    Uses :func:`~mufinder.science.energy_barriers.nudge_along_transverse_imaginary_mode`
    so degenerate imaginary subspaces yield rotation-invariant nudges. Commits
    the nudged :class:`Structure` into ``document.structures`` and either
    creates a child transition-state site (default, preserving the original
    ridge site) or updates the existing site in place (clearing any prior
    relaxation link and invalidating its geometry fingerprint).
    """

    record = document.stopping_sites.get(stopping_site_id)
    if record is None:
        raise ValueError(f"Stopping site {stopping_site_id} was not found.")
    if record.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN:
        raise ValueError("Only transition-state sites can be nudged off a ridge.")
    muon_site = _resolve_record_muon_site(document, record)
    if muon_site is None:
        raise ValueError("This transition state has no underlying muon site record.")

    candidate = phonon_source_candidate_by_key(
        document, record.source_key, include_unrelaxed_transition_states=True
    )
    if candidate is None:
        raise ValueError("Could not build a structure for this transition state.")

    base_structure = candidate.structure
    nudged_raw = nudge_along_transverse_imaginary_mode(
        base_structure,
        mode_vectors_cartesian,
        hop_tangent_cartesian,
        step_ang=step_ang,
        direction_sign=direction_sign,
        mode_eigenvalues=mode_eigenvalues,
        preferred_direction_cartesian=preferred_direction_cartesian,
        min_transverse_angle_deg=min_transverse_angle_deg,
    )
    host_id = record.host_structure_id or document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    nudged_structure = replace(
        nudged_raw,
        label=name.strip() or label.strip() or f"{record.name} (nudged)",
        origin="ridge_nudge",
        parent_structure_id=host_id,
    )

    supercell_matrix = _detect_supercell_matrix(host, nudged_structure)
    host_frac = _host_frame_or_mapped_muon_fractional(host, nudged_structure, supercell_matrix)
    if host_frac is None:
        raise ValueError("Could not determine the nudged muon position.")
    target_charge = (
        canonical_charge_state(record.charge_state)
        or site_key_charge_state(document, muon_site)
        or POSITIVE_MUON_CHARGE_STATE
    )
    snapshot = _snapshot_site_mutation_state(document)

    try:
        document.structures[nudged_structure.id] = nudged_structure

        if not in_place:
            child_site, child_record, canonical_charge, ts_meta = (
                _create_transition_state_site_core(
                    document,
                    host_frac,
                    charge_state=target_charge,
                    label=label,
                    name=name,
                    notes=notes,
                    origin="ridge_nudge",
                    host_structure_id=host_id,
                    seed_structure_id=nudged_structure.id,
                    supercell_matrix=supercell_matrix,
                    metadata={
                        "parent_transition_state_id": str(record.id),
                        "step_ang": float(step_ang),
                        "direction_sign": int(direction_sign),
                    },
                )
            )
            _record_site_provenance(
                document,
                ProvenanceRecord(
                    action="create_transition_state",
                    workflow_stage=WorkflowStage.ENERGY_BARRIERS,
                    parameters={
                        "stopping_site_id": str(child_record.id),
                        "site_id": str(child_site.id),
                        "site_name": child_record.name,
                        "charge_state": canonical_charge,
                        "origin": ts_meta["origin"],
                        "wyckoff_label": child_record.wyckoff_label,
                    },
                ),
            )
            return child_record

        # Pin the site's canonical bare-key charge state BEFORE clearing any primary relaxation.
        key_charge = site_key_charge_state(document, muon_site)
        if key_charge is not None:
            muon_site.properties[SITE_KEY_CHARGE_STATE_PROPERTY] = key_charge

        linked_charge = site_linked_charge_state(document, muon_site)
        if muon_site.relaxation_run_id is not None and linked_charge == target_charge:
            muon_site.clear_relaxation()
            muon_site.status = "generated"

        # Unbind muon-relaxation rows for (muon_site, target_charge) so the nudged TS
        # returns to unrelaxed without deleting historical jobs, runs, results, or
        # disturbing relaxations in another charge state.
        for definition in definitions_for_stage(
            document,
            WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        ):
            config = definition.parameters.get("configuration")
            rows = config.get("rows") if isinstance(config, dict) else None
            if not isinstance(rows, list):
                continue
            for entry in rows:
                if not isinstance(entry, dict):
                    continue
                if uuid_or_none(entry.get("site_id")) != muon_site.id:
                    continue
                row_label = str(entry.get("label", "")).strip()
                row_charge = (
                    canonical_charge_state(
                        str(entry.get("charge_state") or POSITIVE_MUON_CHARGE_STATE)
                    )
                    or POSITIVE_MUON_CHARGE_STATE
                )
                row_job = (
                    muon_relaxation_job_for_row(document, definition, row_label, row_charge)
                    if row_label
                    else None
                )
                effective_charge = charge_state_for_job(row_job) or row_charge
                if effective_charge != target_charge:
                    continue
                entry.pop("site_id", None)
                entry["superseded_site_id"] = str(muon_site.id)

        wrapped = wrap_fractional(host_frac)
        pos_list = [float(wrapped[0]), float(wrapped[1]), float(wrapped[2])]
        if muon_site.relaxation_run_id is None:
            muon_site.initial_fractional_position = list(pos_list)
            if host is not None and host.lattice_vectors:
                lat = np.asarray(host.lattice_vectors, dtype=float)
                if lat.shape == (3, 3):
                    muon_site.initial_cartesian_position = [
                        float(value) for value in (np.asarray(pos_list, dtype=float) @ lat).tolist()
                    ]

        charge_update: dict[str, Any] = {
            "origin": "ridge_nudge",
            "seed_structure_id": str(nudged_structure.id),
            "seed_site_fractional": list(pos_list),
            "step_ang": float(step_ang),
            "direction_sign": int(direction_sign),
        }
        if supercell_matrix is not None:
            charge_update["supercell_matrix"] = supercell_matrix

        raw_meta = muon_site.properties.get("transition_state")
        updated_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        existing_by_charge = updated_meta.get("by_charge")
        by_charge = dict(existing_by_charge) if isinstance(existing_by_charge, Mapping) else {}
        by_charge[target_charge] = dict(charge_update)
        updated_meta["by_charge"] = by_charge
        if muon_site.relaxation_run_id is None:
            updated_meta.update(charge_update)
        muon_site.properties["transition_state"] = updated_meta

        reconcile_stopping_sites(document)
        updated = document.stopping_sites.get(record.id)
        if updated is None:
            raise RuntimeError(
                f"Transition-state record {record.id} was lost after in-place nudge."
            )
        _record_site_provenance(
            document,
            ProvenanceRecord(
                action="nudge_transition_state",
                workflow_stage=WorkflowStage.ENERGY_BARRIERS,
                parameters={
                    "stopping_site_id": str(updated.id),
                    "site_id": str(muon_site.id),
                    "site_name": updated.name,
                    "charge_state": target_charge,
                    "step_ang": float(step_ang),
                    "direction_sign": int(direction_sign),
                },
            ),
        )
        return updated
    except Exception:
        _restore_site_mutation_state(document, snapshot)
        raise


__all__ = [
    "NEEDS_RELAXED_STRUCTURE_REASON",
    "NOT_ELIGIBLE_REASON",
    "ON_PAGE_REASON",
    "RelaxedSiteReason",
    "RelaxedSiteRow",
    "STOPPING_SITE_NOT_ACCEPTED_REASON",
    "SiteCatalogueKind",
    "SiteKindChangeOutcome",
    "SiteKindChangePreview",
    "SiteSelectionAcceptedKinds",
    "SiteSelectionRequest",
    "TRANSITION_STATE_ANALYSIS",
    "TRANSITION_STATE_NOT_ACCEPTED_REASON",
    "TRANSITION_STATE_TEXT",
    "chosen_source_keys",
    "create_transition_state_site",
    "default_transition_state_name",
    "default_uep_site_name",
    "nudge_transition_state_off_ridge",
    "preselected_sites",
    "preview_stopping_site_kind_change",
    "promote_neb_peak_to_transition_state",
    "relaxed_site_rows",
    "relaxed_site_selection_reason",
    "set_stopping_site_kind",
    "simulated_stopping_site_kind_change",
    "site_record_names",
    "site_selection_reason",
    "stale_site_reason",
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
    "STALE_OUTPUT_CONFLICT_REASON",
    "STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON",
    "STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON",
    "STALE_REGROUPED_REASON",
    "STALE_RELAXATION_REASON",
    "STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON",
    "STALE_REPRESENTATIVE_REASON",
    "STALE_TRANSITION_STATE_REMOVED_REASON",
    "STALE_UEP_REGROUPED_REASON",
    "STALE_UEP_SEARCH_REMOVED_REASON",
    "STALE_UEP_SITE_REMOVED_REASON",
    "SiteBrowserRow",
    "SiteCatalogueFilter",
    "SiteUse",
    "SiteUseKind",
    "default_cluster_site_name",
    "keys_leaving_catalogue",
    "pinned_sites_state",
    "pinned_stopping_sites",
    "reconcile_after_magnetic_field_change",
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
    "observed_relaxation_settings",
    "relaxation_input_files_found",
    "site_relaxed_with_text",
    "site_usage",
    "site_use_link_text",
    "store_site_catalogue_filter",
    "stopping_sites_state",
    "stopping_site_by_key",
    "stopping_sites",
    "transition_state_metadata_for_charge",
]
