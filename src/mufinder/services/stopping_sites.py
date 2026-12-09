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
from dataclasses import dataclass, replace
from enum import StrEnum
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any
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
    STOPPING_SITE_UEP_ORIGIN,
    CalculationDefinition,
    CalculationRun,
    Job,
    RelaxationAnalysisWorkspace,
    Result,
    StoppingSite,
    Structure,
    utc_now,
)
from mufinder.domain.text import plural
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
from mufinder.science.lattice import nearest_image_distance, nearest_image_distance_matrix
from mufinder.science.relaxation_analysis import RelaxationClusterSummary, RelaxedMuonSite
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    spglib_cell,
    symmetry_operations,
    symmetry_orbit,
)
from mufinder.science.uep_clustering import UEP_GROUPING_METHOD
from mufinder.science.wyckoff_analysis import assign_cluster_wyckoff_sites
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
#: Why a kept UEP record is stale once its UEP search or source job is gone.
STALE_UEP_SEARCH_REMOVED_REASON = "Its UEP search was removed."
#: Why a kept UEP record is stale once its UEP search was regrouped without it.
STALE_UEP_REGROUPED_REASON = "Its UEP search was regrouped without it."
#: Why a kept generated UEP record is stale once its generated site was removed.
STALE_UEP_SITE_REMOVED_REASON = "Its generated UEP site was removed."

#: The reasons of a record kept only because a downstream row uses it.
_ORPHAN_REASONS = frozenset(
    {
        STALE_ANALYSIS_DELETED_REASON,
        STALE_GROUPING_CLEARED_REASON,
        STALE_REGROUPED_REASON,
        STALE_GROUPED_REASON,
        STALE_RELAXATION_REASON,
        STALE_UEP_SEARCH_REMOVED_REASON,
        STALE_UEP_REGROUPED_REASON,
        STALE_UEP_SITE_REMOVED_REASON,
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
        else:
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
        return record.id == entry.stopping_site_id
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
            uses.append(_DownstreamUse(use, key=key))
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
            uses.append(_DownstreamUse(SiteUse(kind, key, label, kind.value, key), jobs=jobs))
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


def _field_site_job_ids(properties: object) -> tuple[UUID, ...]:
    # Deferred: ``magnetic_field_sites`` imports the analysis workspaces, which import this module.
    from mufinder.services.magnetic_field_sites import site_source_job_ids

    return site_source_job_ids(properties if isinstance(properties, Mapping) else None)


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
    return [
        document.stopping_sites[site_id]
        for site_id in candidate_ids
        if not _kept_record_stays(document.stopping_sites[site_id], usage)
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
        uses.append(entry.use)
    return uses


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
    tolerance = _match_tolerance_ang(workspace.clustering)
    eligible_preserved = (
        _eligible_preserved_annotations(workspace, context)
        if workspace.preserved_site_annotations
        else []
    )
    matched, preserved_matched = _match_records(
        previous, eligible_preserved, ranked, lattice, tolerance
    )
    charge_state = canonical_charge_state(workspace.charge_state) or POSITIVE_MUON_CHARGE_STATE
    records: list[StoppingSite] = []
    for index, site in enumerate(ranked):
        rank = index + 1
        existing_match = matched.get(index)
        if existing_match is not None:
            record = existing_match
            reserved_ids.add(record.id)
        elif (preserved := preserved_matched.get(index)) is not None:
            entry_site_id = uuid_or_none(preserved.get("site_id"))
            record_id = (
                entry_site_id
                if entry_site_id is not None and entry_site_id not in reserved_ids
                else uuid4()
            )
            reserved_ids.add(record_id)
            raw_name = str(preserved.get("name", "")).strip()
            name_is_custom = preserved.get("name_is_custom") is True and bool(raw_name)
            raw_notes = preserved.get("notes")
            notes = raw_notes if isinstance(raw_notes, str) else ""
            record = StoppingSite(
                id=record_id,
                name=raw_name if name_is_custom else "",
                name_is_custom=name_is_custom,
                notes=notes,
                created_at=utc_now(),
            )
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
    document: ProjectDocument, record: StoppingSite, grouped_job_ids: set[UUID]
) -> str:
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
    cleared grouping so ids, custom names and notes survive; refreshes default
    names; remembers pruned custom-annotated cluster records on ungrouped
    workspaces while at least one member relaxation remains eligible in the
    workspace; keeps an unmatched record only while a downstream row uses it and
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
    previous_uep: list[StoppingSite] = []
    for record in existing:
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN and record.workspace_id is not None:
            previous_by_workspace.setdefault(record.workspace_id, []).append(record)
        elif record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
            previous_singles.append(record)
        elif record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
            previous_uep.append(record)

    ordered_workspaces = sorted(
        document.analysis_workspaces.values(),
        key=lambda item: (item.position, item.created_at, str(item.id)),
    )
    reserved_ids: set[UUID] = {record.id for record in existing}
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
        )
        if records:
            grouped[workspace.id] = workspace
            # A relaxation added after the grouping was applied keeps its own record.
            grouped_job_ids |= set(workspace.job_ids) - ungrouped
            live.extend(records)
    live.extend(_single_records(document, grouped_job_ids, previous_singles, context))
    live.extend(_uep_records(document, previous_uep))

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
            elif not _kept_record_stays(record, usage):
                continue
        if same_record_in_live:
            record.id = uuid4()
            record.created_at = utc_now()
        record.stale_reason = _orphan_reason(document, record, grouped_job_ids)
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
        _update_preserved_annotations(
            workspace,
            previous_by_workspace.get(workspace.id, ()),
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
        stale_to_drop = [record for record in orphans if record.id not in used_ids]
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
    origin_kind: str = STOPPING_SITE_CLUSTER_ORIGIN
    warning_text: str = ""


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
        {(row.charge_state, row.charge_label) for row in rows if row.charge_state},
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
            SurveyMarkerKind.UEP_MINIMUM
            if row.origin_kind == STOPPING_SITE_UEP_ORIGIN
            else SurveyMarkerKind.SITE,
            row.wyckoff_label,
            row.name,
        )
        for row in rows
    )
    return SurveyLayer("muon_sites", "", markers)


# --- choosing sites ----------------------------------------------------------

#: Why a site cannot be chosen on a page that already lists it.
ON_PAGE_REASON = "It is already on this page."
#: Why a relaxed-site page cannot use a site whose representative has no eligible relaxation.
NOT_ELIGIBLE_REASON = "It has no completed relaxation to start from."
#: Why a page that requires a relaxed structure cannot use an unrelaxed UEP site.
NEEDS_RELAXED_STRUCTURE_REASON = "Needs a relaxed structure."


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
    by accident). ``allow_unrelaxed`` controls whether unrelaxed UEP sites can
    be chosen (``False`` by default, giving :data:`NEEDS_RELAXED_STRUCTURE_REASON`).
    With ``many`` any number of sites may be chosen and every pinned site the
    page can use and does not list yet starts chosen; otherwise one. ``verb``
    and ``noun`` word the accept button (:meth:`accept_label`).
    """

    prompt: str
    reason: Callable[[StoppingSite], str] = stale_site_reason
    on_page: frozenset[str] = frozenset()
    many: bool = True
    verb: str = "Add"
    noun: tuple[str, str] = ("site", "sites")
    allow_unrelaxed: bool = False
    allow_already_selected: bool = False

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
    if not request.allow_unrelaxed and record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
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
    "NEEDS_RELAXED_STRUCTURE_REASON",
    "NOT_ELIGIBLE_REASON",
    "ON_PAGE_REASON",
    "RelaxedSiteReason",
    "RelaxedSiteRow",
    "SiteSelectionRequest",
    "chosen_source_keys",
    "default_uep_site_name",
    "preselected_sites",
    "relaxed_site_rows",
    "relaxed_site_selection_reason",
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
    "STALE_REGROUPED_REASON",
    "STALE_RELAXATION_REASON",
    "STALE_REPRESENTATIVE_REASON",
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
    "site_relaxed_with_text",
    "site_usage",
    "site_use_link_text",
    "store_site_catalogue_filter",
    "stopping_sites_state",
    "stopping_site_by_key",
    "stopping_sites",
]
