"""The relaxation analysis workspaces of a project, and pinning one to the Muon Sites summary.

A workspace groups completed muon relaxations of one charge state for clustering.
The project stores each workspace's scientific fields as a durable
:class:`~mufinder.domain.models.RelaxationAnalysisWorkspace` entity in
``document.analysis_workspaces`` (persisted under
``entities/analysis_workspaces/<id>.json``) and keeps its display-only view
state (``show_shifted_positions``, ``viewer_state``, ``displacement_state``) in
``ui_state["relaxation_analysis_view_states"][str(workspace_id)]``. This module
assembles and splits those two halves behind the workspace dict shape
(:func:`default_workspace_state`, :data:`WORKSPACE_SCHEMA_VERSION`) that the
Relaxation Analysis page edits, adds a workspace with its Journal record,
deletes one with its view state and any Muon Sites summary pin taken from it,
takes relaxation jobs that leave the project, are started again, or are
continued out of every workspace holding them, as ``Remove from analysis`` does
(:func:`release_removed_relaxations`, :func:`release_and_reconcile_relaxation_ids`,
and :func:`release_and_reconcile_relaxations`, with
:func:`relaxation_removal_note` for the action's confirmation or warning),
records an applied grouping as a finding, says what to ask before a grouping
is applied to a pinned analysis (:func:`apply_grouping_confirmation`), and pins a
workspace's distinct sites to the summary after checking that it can be shown
there. Removing a pin is
:func:`~mufinder.services.muon_sites_summary.unpin_muon_sites`. Storing the
workspaces reconciles the project's stopping sites
(:mod:`mufinder.services.stopping_sites`), one per cluster.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
import copy
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
import logging
from typing import Any
from uuid import UUID, uuid4

from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    muon_charge_state_label,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
    Job,
    RelaxationAnalysisWorkspace,
    Structure,
    as_aware_utc,
    utc_now,
)
from mufinder.persistence.codec import parse_datetime, uuid_or_none
from mufinder.persistence.project_codec import decode_preserved_site_annotations
from mufinder.persistence.migrations import (
    RELAXATION_ANALYSIS_VIEW_STATES_KEY,
    extract_workspace_view_state,
    workspace_uuid_from_raw,
)
from mufinder.services.analysis_grouping import (
    DEFAULT_GROUPING_SETTINGS,
    cleared_clustering_state,
    has_applied_grouping,
)
from mufinder.services.muon_sites_summary import (
    analysis_workspace_created_record,
    build_muon_sites_summary_snapshot,
    muon_sites_summary_snapshots,
    relaxed_sites_grouped_record,
    store_muon_sites_summary_snapshot,
    unpin_muon_sites,
    workspace_job_ids,
)
from mufinder.services.project_document import ProjectDocument, append_provenance
from mufinder.services import stopping_sites as _stopping_sites
from mufinder.services.study_findings import record_finding

LOGGER = logging.getLogger(__name__)

WORKSPACE_SCHEMA_VERSION = 1


def workspace_name(workspace: Mapping[str, object]) -> str:
    """Return a workspace's display name, defaulting to ``Relaxation analysis``."""

    return str(workspace.get("name", "Relaxation analysis")).strip() or "Relaxation analysis"


def default_workspace_state(
    *,
    name: str,
    charge_state: str,
    host_structure_id: UUID,
    job_ids: Sequence[UUID],
) -> dict[str, object]:
    """Return a persisted workspace state dict."""

    return {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "id": str(uuid4()),
        "name": str(name).strip() or "Relaxation analysis",
        "charge_state": str(charge_state),
        "host_structure_id": str(host_structure_id),
        "job_ids": [str(job_id) for job_id in job_ids],
        "show_shifted_positions": False,
        "clustering": {**DEFAULT_GROUPING_SETTINGS, "tolerance_scan": [], "result": None},
        "viewer_state": {},
        "displacement_state": {},
    }


def _normalized_charge_state(value: object) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else POSITIVE_MUON_CHARGE_STATE


def _workspace_dict(
    workspace: RelaxationAnalysisWorkspace,
    view_state: Mapping[str, Any] | None,
) -> dict[str, object]:
    raw_view = view_state if isinstance(view_state, Mapping) else {}
    raw_viewer = raw_view.get("viewer_state")
    raw_displacement = raw_view.get("displacement_state")
    return {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "id": str(workspace.id),
        "name": workspace.name,
        "charge_state": _normalized_charge_state(workspace.charge_state),
        "host_structure_id": (
            "" if workspace.host_structure_id is None else str(workspace.host_structure_id)
        ),
        "job_ids": [str(job_id) for job_id in workspace.job_ids],
        "show_shifted_positions": bool(raw_view.get("show_shifted_positions", False)),
        "clustering": copy.deepcopy(workspace.clustering),
        "viewer_state": (
            copy.deepcopy(dict(raw_viewer)) if isinstance(raw_viewer, Mapping) else {}
        ),
        "displacement_state": (
            copy.deepcopy(dict(raw_displacement)) if isinstance(raw_displacement, Mapping) else {}
        ),
    }


def has_analysis_workspaces(document: ProjectDocument | None) -> bool:
    """Return whether ``document`` holds any relaxation-analysis workspaces."""

    return document is not None and bool(document.analysis_workspaces)


def analysis_workspace_count(document: ProjectDocument | None) -> int:
    """Return how many relaxation-analysis workspaces ``document`` holds."""

    return 0 if document is None else len(document.analysis_workspaces)


def analysis_workspace_labels(document: ProjectDocument | None) -> list[tuple[str, str]]:
    """Return ``(workspace_id, name)`` pairs in tab order without copying clustering data."""

    if document is None:
        return []
    ordered = sorted(
        document.analysis_workspaces.values(),
        key=lambda workspace: (workspace.position, workspace.created_at, str(workspace.id)),
    )
    return [
        (str(workspace.id), workspace.name.strip() or "Relaxation analysis")
        for workspace in ordered
    ]


def analysis_workspaces(document: ProjectDocument | None) -> list[dict[str, object]]:
    """Return copies of the stored workspaces in tab order, assembled with view state.

    A caller may mutate a returned workspace dict without changing the project
    until it stores the list with :func:`set_analysis_workspaces`.
    """

    if document is None:
        return []
    ordered = sorted(
        document.analysis_workspaces.values(),
        key=lambda workspace: (workspace.position, workspace.created_at, str(workspace.id)),
    )
    raw_view_states = document.ui_state.get(RELAXATION_ANALYSIS_VIEW_STATES_KEY)
    view_states = raw_view_states if isinstance(raw_view_states, Mapping) else {}
    return [_workspace_dict(workspace, view_states.get(str(workspace.id))) for workspace in ordered]


def _grouping_inputs(
    workspaces: Mapping[UUID, RelaxationAnalysisWorkspace],
) -> dict[UUID, tuple[object, ...]]:
    """Return what a workspace's stopping sites are built from, per workspace."""

    return {
        workspace_id: (
            workspace.charge_state,
            workspace.host_structure_id,
            workspace.job_ids,
            workspace.clustering,
        )
        for workspace_id, workspace in workspaces.items()
    }


def set_analysis_workspaces(
    document: ProjectDocument | None, workspaces: Sequence[Mapping[str, object]]
) -> None:
    """Store ``workspaces`` as durable entities and split display-only view state to ``ui_state``.

    When a workspace is added or deleted, or its relaxations, grouping, charge
    state or host change, the stopping sites are reconciled
    (:func:`~mufinder.services.stopping_sites.reconcile_stopping_sites`).
    """

    if document is None:
        return
    existing = document.analysis_workspaces
    latest_created = max((workspace.created_at for workspace in existing.values()), default=None)
    new_entities: dict[UUID, RelaxationAnalysisWorkspace] = {}
    new_view_states: dict[str, dict[str, Any]] = {}

    for workspace in workspaces:
        if not isinstance(workspace, Mapping):
            continue
        if "id" in workspace:
            ws_uuid = workspace_uuid_from_raw(workspace["id"], allow_blank=False)
            if ws_uuid is None:
                continue
        else:
            ws_uuid = uuid4()

        previous = existing.get(ws_uuid)
        if ws_uuid in new_entities:
            position = new_entities[ws_uuid].position
            created_at = new_entities[ws_uuid].created_at
        else:
            position = len(new_entities)
            if previous is not None:
                created_at = previous.created_at
            else:
                raw_created = workspace.get("created_at")
                parsed_created = None
                if isinstance(raw_created, str) and raw_created.strip():
                    try:
                        parsed_created = parse_datetime(raw_created)
                    except ValueError:
                        parsed_created = None
                if parsed_created is not None:
                    created_at = as_aware_utc(parsed_created)
                else:
                    created_at = utc_now()
                    if latest_created is not None and created_at <= latest_created:
                        created_at = latest_created + timedelta(microseconds=1)
                if latest_created is None or created_at > latest_created:
                    latest_created = created_at

        raw_jobs = workspace.get("job_ids")
        job_ids = (
            [job_id for job_id in map(uuid_or_none, raw_jobs) if job_id is not None]
            if isinstance(raw_jobs, Sequence) and not isinstance(raw_jobs, (str, bytes))
            else []
        )
        raw_clustering = workspace.get("clustering")
        clustering = (
            copy.deepcopy(dict(raw_clustering)) if isinstance(raw_clustering, Mapping) else {}
        )
        charge_state = _normalized_charge_state(workspace.get("charge_state"))
        host_structure_id = uuid_or_none(workspace.get("host_structure_id"))
        same_context = (
            previous is not None
            and previous.host_structure_id == host_structure_id
            and _normalized_charge_state(previous.charge_state) == charge_state
        )
        if "preserved_site_annotations" in workspace:
            preserved_site_annotations = (
                decode_preserved_site_annotations(workspace.get("preserved_site_annotations"))
                if previous is None or same_context
                else []
            )
        elif same_context and previous is not None:
            preserved_site_annotations = copy.deepcopy(previous.preserved_site_annotations)
        else:
            preserved_site_annotations = []

        new_entities[ws_uuid] = RelaxationAnalysisWorkspace(
            id=ws_uuid,
            name=workspace_name(workspace),
            charge_state=charge_state,
            host_structure_id=host_structure_id,
            job_ids=job_ids,
            clustering=clustering,
            position=position,
            preserved_site_annotations=preserved_site_annotations,
            created_at=created_at,
        )

        ws_id_str = str(ws_uuid)
        view_state = extract_workspace_view_state(workspace)
        if view_state is not None:
            new_view_states[ws_id_str] = view_state
        else:
            new_view_states.pop(ws_id_str, None)

    grouping_inputs_changed = _grouping_inputs(existing) != _grouping_inputs(new_entities)
    document.analysis_workspaces = new_entities
    if grouping_inputs_changed:
        _stopping_sites.reconcile_stopping_sites(document)
    if new_view_states:
        document.ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] = new_view_states
    else:
        document.ui_state.pop(RELAXATION_ANALYSIS_VIEW_STATES_KEY, None)


def find_analysis_workspace(
    document: ProjectDocument | None, workspace_id: object
) -> dict[str, object] | None:
    """Return a copy of the first workspace whose id is ``workspace_id``, else ``None``."""

    return next(
        (
            workspace
            for workspace in analysis_workspaces(document)
            if str(workspace.get("id", "")) == str(workspace_id)
        ),
        None,
    )


def add_analysis_workspace(document: ProjectDocument, workspace: Mapping[str, object]) -> bool:
    """Append ``workspace`` to the project and record its creation in the Journal.

    The workspace id is resolved to a canonical UUID before recording provenance
    (minting one when omitted, remapping non-UUID strings deterministically, and
    raising ``ValueError`` for an explicitly blank or non-string id). The
    workspace is stored first and its record written after, so the Journal never
    names a workspace the project does not hold. A record that cannot be written
    is logged and the workspace kept, as a finding's is: the caller still saves
    and shows it. Returns whether the record was written.
    """

    resolved = dict(workspace)
    if "id" in resolved:
        ws_uuid = workspace_uuid_from_raw(resolved["id"], allow_blank=False)
        if ws_uuid is None:
            raise ValueError("Analysis workspace id must be a non-empty string or UUID.")
    else:
        ws_uuid = uuid4()
    resolved["id"] = str(ws_uuid)
    resolved["charge_state"] = _normalized_charge_state(resolved.get("charge_state"))

    record = analysis_workspace_created_record(resolved)
    workspaces = analysis_workspaces(document)
    workspaces.append(resolved)
    set_analysis_workspaces(document, workspaces)
    try:
        append_provenance(document, record)
    except OSError:
        LOGGER.exception("Could not write the record of analysis workspace %s", resolved["id"])
        return False
    return True


def pinned_charge_states(document: ProjectDocument | None, workspace_id: object) -> list[str]:
    """Return the charge states whose Muon Sites summary pin came from ``workspace_id``."""

    return [
        str(charge_state)
        for charge_state, snapshot in muon_sites_summary_snapshots(document).items()
        if isinstance(snapshot, dict) and str(snapshot.get("workspace_id", "")) == str(workspace_id)
    ]


@dataclass(frozen=True)
class GroupingConfirmation:
    """The question asked before a grouping is applied to a pinned analysis."""

    title: str
    text: str
    detail: str
    accept_label: str


def apply_grouping_confirmation(
    document: ProjectDocument | None, workspace_id: object
) -> GroupingConfirmation | None:
    """Return the question to ask before applying a grouping to ``workspace_id``, or ``None``.

    An analysis pinned to the Muon Sites summary is asked about every time,
    since the summary and the workflows that list pinned sites follow its
    grouping; an unpinned one is not.
    """

    workspace = find_analysis_workspace(document, workspace_id)
    charge_states = pinned_charge_states(document, workspace_id)
    if workspace is None or not charge_states:
        return None
    charge_label = muon_charge_state_label(charge_states[0])
    return GroupingConfirmation(
        title="Apply grouping",
        text=f"Apply this grouping to '{workspace_name(workspace)}'?",
        detail=(
            f"Its {charge_label} sites are pinned to the Muon Sites summary. The summary and "
            "the workflows that list pinned sites will change to the new grouping."
        ),
        accept_label="Apply grouping",
    )


@dataclass(frozen=True)
class WorkspaceRemovalResult:
    """Outcome of removing relaxation job ids from an analysis workspace."""

    removed_job_ids: tuple[UUID, ...]
    remaining_job_count: int
    grouping_cleared: bool
    unpinned_charge_states: tuple[str, ...]


def remove_relaxations_from_workspace(
    document: ProjectDocument,
    workspace_id: object,
    job_ids: Sequence[UUID | str],
) -> WorkspaceRemovalResult | None:
    """Remove ``job_ids`` from one workspace without touching the project's relaxation jobs.

    Any applied clustering result and tolerance scan are cleared while keeping
    the workspace's saved grouping method and tolerances. When an applied
    grouping is cleared, any Muon Sites summary pin sourced from this workspace
    is unpinned as well. Returns ``None`` when no workspace has ``workspace_id``.
    """

    return _remove_relaxations(document, job_ids, {str(workspace_id)}).get(str(workspace_id))


def _remove_relaxations(
    document: ProjectDocument,
    job_ids: Iterable[UUID | str],
    workspace_ids: Collection[str] | None,
) -> dict[str, WorkspaceRemovalResult]:
    """Remove ``job_ids`` from the workspaces ``workspace_ids`` names (``None``: every one).

    Every workspace is edited first and the list stored once, so the stopping
    sites are reconciled once, against every cleared grouping at the same
    time; then the pins taken from the cleared analyses are removed. Returns
    the result of each workspace named, or of each holding a job for ``None``.
    """

    remove_set = {job_id for job_id in map(uuid_or_none, job_ids) if job_id is not None}
    workspaces = analysis_workspaces(document)
    results: dict[str, WorkspaceRemovalResult] = {}
    pinned: list[str] = []
    for index, workspace in enumerate(workspaces):
        workspace_id = str(workspace.get("id", ""))
        if workspace_ids is not None and workspace_id not in workspace_ids:
            continue
        current_ids = workspace_job_ids(workspace)
        removed: list[UUID] = []
        kept: list[UUID] = []
        seen_removed: set[UUID] = set()
        for job_id in current_ids:
            if job_id not in remove_set:
                kept.append(job_id)
            elif job_id not in seen_removed:
                removed.append(job_id)
                seen_removed.add(job_id)
        if not removed:
            if workspace_ids is not None:
                results[workspace_id] = WorkspaceRemovalResult(
                    removed_job_ids=(),
                    remaining_job_count=len(current_ids),
                    grouping_cleared=False,
                    unpinned_charge_states=(),
                )
            continue
        had_grouping = has_applied_grouping(workspace.get("clustering"))
        # Read before the workspaces are stored: their reconcile drops a pin on an ungrouped analysis.
        unpinned = pinned_charge_states(document, workspace_id) if had_grouping else []
        pinned.extend(unpinned)
        workspace["job_ids"] = [str(job_id) for job_id in kept]
        workspace["clustering"] = cleared_clustering_state(workspace.get("clustering"))
        workspaces[index] = workspace
        results[workspace_id] = WorkspaceRemovalResult(
            removed_job_ids=tuple(removed),
            remaining_job_count=len(kept),
            grouping_cleared=had_grouping,
            unpinned_charge_states=tuple(unpinned),
        )
    if any(result.removed_job_ids for result in results.values()):
        set_analysis_workspaces(document, workspaces)
        for charge_state in pinned:
            unpin_muon_sites(document, charge_state)
    return results


def _holding_workspaces(
    document: ProjectDocument | None, job_ids: Iterable[UUID | str]
) -> tuple[list[dict[str, object]], set[UUID]]:
    """Return the workspaces, in tab order, that hold any of ``job_ids``, and those ids."""

    wanted = {job_id for job_id in map(uuid_or_none, job_ids) if job_id is not None}
    if not wanted:
        return [], wanted
    holding = [
        workspace
        for workspace in analysis_workspaces(document)
        if wanted.intersection(workspace_job_ids(workspace))
    ]
    return holding, wanted


def _quoted_names(names: Sequence[str]) -> str:
    quoted = [f"'{name}'" for name in names]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def relaxation_removal_note(document: ProjectDocument | None, job_ids: Iterable[UUID | str]) -> str:
    """Return what removing, restarting, or continuing ``job_ids`` does to analyses.

    For the action's confirmation or warning: one sentence naming each analysis
    holding one of the jobs whose grouping :func:`release_removed_relaxations`
    clears, and whether its sites are unpinned from the Muon Sites summary.
    ``""`` when no such analysis holds a grouping.
    """

    holding, _wanted = _holding_workspaces(document, job_ids)
    grouped = [
        workspace for workspace in holding if has_applied_grouping(workspace.get("clustering"))
    ]
    if not grouped:
        return ""
    names = [workspace_name(workspace) for workspace in grouped]
    pinned = [
        workspace_name(workspace)
        for workspace in grouped
        if pinned_charge_states(document, workspace.get("id"))
    ]
    if len(names) == 1:
        text = f"The grouping of analysis {_quoted_names(names)} will be cleared"
        unpinned = " and its sites"
    elif len(pinned) == len(names):
        text = f"The groupings of analyses {_quoted_names(names)} will be cleared"
        unpinned = " and their sites"
    else:
        text = f"The groupings of analyses {_quoted_names(names)} will be cleared"
        unpinned = f" and the sites of {_quoted_names(pinned)}" if pinned else ""
    if pinned:
        text += f"{unpinned} unpinned from the Muon Sites summary"
    return f"{text}."


def removal_annotation_note(
    document: ProjectDocument | None, workspace_id: object, job_ids: Iterable[UUID | str]
) -> str:
    """Return what removing ``job_ids`` from an analysis does to its sites' names.

    For the ``Remove from analysis`` confirmation: the custom names and notes of
    a site whose relaxations all leave are discarded, whether the site is in the
    grouping or remembered while the grouping is cleared, and the grouping's
    other annotated sites show default names until it is re-applied, when it
    gives them back. ``""`` when no custom name or notes are affected.
    """

    removed = {job for job in map(uuid_or_none, job_ids) if job is not None}
    annotated = _stopping_sites.annotated_analysis_sites(document, workspace_id)
    lost = [
        record
        for record in annotated
        if set(record.member_job_ids or [record.representative_job_id]) <= removed
    ]
    if not annotated:
        workspace = (
            document.analysis_workspaces.get(uuid_or_none(workspace_id))  # type: ignore[arg-type]
            if document is not None
            else None
        )
        remaining = set(workspace.job_ids) - removed if workspace is not None else set()
        for entry in workspace.preserved_site_annotations if workspace is not None else ():
            listed = entry.get("member_job_ids")
            raw = [
                *(listed if isinstance(listed, list) else []),
                entry.get("representative_job_id"),
            ]
            members = {job for job in map(uuid_or_none, raw) if job is not None}
            if members and not members & remaining and members & removed:
                return "Custom names and notes of the removed relaxations' sites are discarded."
        return ""
    if len(lost) == len(annotated):
        return "Custom names and notes of the removed relaxations' sites are discarded."
    waiting = "show default names and no notes until its grouping is re-applied"
    if lost:
        return (
            "Custom names and notes of the removed relaxations' sites are discarded; "
            f"its other sites {waiting}."
        )
    return f"Its sites {waiting}."


def deletion_annotation_note(document: ProjectDocument | None, workspace_id: object) -> str:
    """Return what deleting analysis ``workspace_id`` does to its sites' names.

    For the ``Delete analysis`` confirmation: the custom names and notes given to
    its sites, live or remembered for a re-applied grouping, are discarded. ``""``
    when there are none.
    """

    workspace = (
        document.analysis_workspaces.get(uuid_or_none(workspace_id))  # type: ignore[arg-type]
        if document is not None
        else None
    )
    remembered = workspace is not None and bool(workspace.preserved_site_annotations)
    if remembered or _stopping_sites.annotated_analysis_sites(document, workspace_id):
        return "Custom names and notes given to its sites are discarded."
    return ""


def release_removed_relaxations(
    document: ProjectDocument | None, job_ids: Iterable[UUID | str]
) -> tuple[WorkspaceRemovalResult, ...]:
    """Take removed, restarted, or continued relaxation jobs out of every workspace holding them.

    The same removal as :func:`remove_relaxations_from_workspace`, behind
    ``Remove from analysis``: the jobs leave each workspace's list, an applied
    grouping is cleared (its method and tolerances kept), a Muon Sites summary
    pin taken from it is removed, and the stopping sites are reconciled, once
    for every workspace together. Returns one result per workspace that held
    any of the jobs, in tab order.
    """

    if document is None:
        return ()
    return tuple(_remove_relaxations(document, job_ids, None).values())


def release_and_reconcile_relaxation_ids(
    document: ProjectDocument | None, job_ids: Iterable[UUID | str]
) -> tuple[WorkspaceRemovalResult, ...]:
    """Release invalidated or removed muon-relaxation job IDs and reconcile stopping sites.

    Calls :func:`release_removed_relaxations` inside a failure guard. Storing
    edited workspaces already reconciles the project's stopping sites; when no
    workspace held any of ``job_ids``, or if releasing raises, falls back to a
    failure-safe :func:`~mufinder.services.stopping_sites.reconcile_stopping_sites`
    call. A failure is logged and never undoes the job change.
    """

    if document is None:
        return ()
    ids = tuple(job_ids)
    if not ids:
        return ()
    released: tuple[WorkspaceRemovalResult, ...] = ()
    try:
        released = release_removed_relaxations(document, ids)
    except Exception:  # noqa: BLE001 - the job change stands; analyses catch up when edited.
        LOGGER.exception("Could not take invalidated relaxations out of their analyses")
    else:
        if any(result.removed_job_ids for result in released):
            return released  # Storing the workspaces reconciled the stopping sites.
    try:
        _stopping_sites.reconcile_stopping_sites(document)
    except Exception:  # noqa: BLE001 - the job change stands; records catch up on next reconcile.
        LOGGER.exception("Could not reconcile the stopping sites")
    return released


def release_and_reconcile_relaxations(
    document: ProjectDocument | None, jobs: Iterable[Job]
) -> tuple[WorkspaceRemovalResult, ...]:
    """Release invalidated or removed muon relaxations from workspaces and reconcile stopping sites.

    Filters ``jobs`` to :attr:`~mufinder.domain.enums.WorkflowStage.MUON_RELAXATION`
    and delegates to :func:`release_and_reconcile_relaxation_ids`.
    """

    if document is None:
        return ()
    relaxations = [job.id for job in jobs if job.workflow_stage == WorkflowStage.MUON_RELAXATION]
    return release_and_reconcile_relaxation_ids(document, relaxations)


def delete_analysis_workspace(document: ProjectDocument, workspace_id: object) -> list[str] | None:
    """Delete a workspace and any summary pin taken from it.

    Only the workspace goes: the relaxations it drew on stay in the project.
    Returns the charge states whose pin was removed, or ``None`` when no
    workspace has that id.
    """

    workspaces = analysis_workspaces(document)
    index = next(
        (
            position
            for position, workspace in enumerate(workspaces)
            if str(workspace.get("id", "")) == str(workspace_id)
        ),
        None,
    )
    if index is None:
        return None
    # Read before the workspaces are stored: their reconcile drops a pin on a deleted analysis.
    unpinned = pinned_charge_states(document, workspace_id)
    del workspaces[index]
    set_analysis_workspaces(document, workspaces)
    for charge_state in unpinned:
        unpin_muon_sites(document, charge_state)
    return unpinned


def workspace_host(
    document: ProjectDocument | None, workspace: Mapping[str, object]
) -> Structure | None:
    """Return the host structure a workspace was made for, if the project still has it."""

    if document is None:
        return None
    host_id = uuid_or_none(workspace.get("host_structure_id"))
    return document.structures.get(host_id) if host_id is not None else None


def record_grouping_applied(document: ProjectDocument, workspace_id: object) -> bool:
    """Record the grouping applied to a workspace as a finding.

    A repeat of the latest finding the same day adds no record. Returns whether
    the workspace has a grouping to record, repeat or not, so the caller saves
    the grouping either way.
    """

    workspace = find_analysis_workspace(document, workspace_id)
    if workspace is None:
        return False
    record = relaxed_sites_grouped_record(workspace, workspace_host(document, workspace))
    if record is None:
        return False
    record_finding(document, record)
    return True


class PinRefusal(Enum):
    """Why a workspace's sites cannot be pinned to the Muon Sites summary."""

    #: The workspace has no clustering result, so it has no distinct sites.
    NOT_CLUSTERED = "not_clustered"
    #: The workspace was made for a host structure that is not the active host.
    OTHER_HOST = "other_host"
    #: The summary has no panel for the workspace's charge state.
    UNSUPPORTED_CHARGE_STATE = "unsupported_charge_state"


@dataclass(frozen=True)
class PinResult:
    """The outcome of pinning a workspace: the charge state pinned, or why not."""

    charge_state: str | None = None
    refusal: PinRefusal | None = None


def _build_validated_pin(
    document: ProjectDocument, workspace_id: object
) -> tuple[PinResult, dict[str, object] | None] | None:
    workspace = find_analysis_workspace(document, workspace_id)
    if workspace is None:
        return None
    snapshot = build_muon_sites_summary_snapshot(workspace, workspace_host(document, workspace))
    if snapshot is None:
        return PinResult(refusal=PinRefusal.NOT_CLUSTERED), None
    host_id = document.project.host_structure_id
    if str(snapshot.get("host_structure_id", "")) != ("" if host_id is None else str(host_id)):
        return PinResult(refusal=PinRefusal.OTHER_HOST), None
    charge_state = str(snapshot.get("charge_state", POSITIVE_MUON_CHARGE_STATE))
    if charge_state not in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        return PinResult(refusal=PinRefusal.UNSUPPORTED_CHARGE_STATE), None
    return PinResult(charge_state=charge_state), snapshot


def validate_pin_analysis_workspace(
    document: ProjectDocument, workspace_id: object
) -> PinResult | None:
    """Validate whether ``workspace_id`` can be pinned without modifying the project."""

    checked = _build_validated_pin(document, workspace_id)
    return None if checked is None else checked[0]


def pin_analysis_workspace(document: ProjectDocument, workspace_id: object) -> PinResult | None:
    """Pin a workspace's distinct sites to the Muon Sites summary.

    The pin replaces the charge state's earlier one. It is refused when the
    workspace has no clustering result, when it was made for a host other than
    the active one (its sites are fractional coordinates in that host's cell),
    or when the summary has no panel for its charge state. Returns ``None``
    when no workspace has that id.
    """

    checked = _build_validated_pin(document, workspace_id)
    if checked is None:
        return None
    result, snapshot = checked
    if result.refusal is not None or snapshot is None or result.charge_state is None:
        return result
    store_muon_sites_summary_snapshot(document, result.charge_state, snapshot)
    return result


__all__ = [
    "PinRefusal",
    "PinResult",
    "RELAXATION_ANALYSIS_VIEW_STATES_KEY",
    "WORKSPACE_SCHEMA_VERSION",
    "GroupingConfirmation",
    "WorkspaceRemovalResult",
    "add_analysis_workspace",
    "apply_grouping_confirmation",
    "analysis_workspace_count",
    "analysis_workspace_labels",
    "analysis_workspaces",
    "default_workspace_state",
    "delete_analysis_workspace",
    "find_analysis_workspace",
    "has_analysis_workspaces",
    "pin_analysis_workspace",
    "pinned_charge_states",
    "record_grouping_applied",
    "relaxation_removal_note",
    "release_and_reconcile_relaxation_ids",
    "release_and_reconcile_relaxations",
    "release_removed_relaxations",
    "remove_relaxations_from_workspace",
    "set_analysis_workspaces",
    "validate_pin_analysis_workspace",
    "workspace_host",
    "workspace_name",
]
