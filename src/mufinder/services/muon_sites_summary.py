"""The pinned Muon Sites summary and the downstream sources it selects.

The Muon Sites summary pins, per muon charge state, one relaxation analysis
workspace with "Pin to Summary". The stored pin names the analysis and keeps the
header an exported summary starts with; the pinned sites themselves are the
analysis's :class:`~mufinder.domain.models.StoppingSite` records marked
``pinned`` (:mod:`mufinder.services.stopping_sites`), so the summary follows the
analysis's current grouping. This module builds, stores and validates the pins,
reads the pinned records, and resolves each pinned site to the relaxed
:class:`~mufinder.domain.models.MuonSite` that
quantum corrections and energy barriers start from, through the same
eligibility rules as :func:`~mufinder.services.source_candidates.eligible_quantum_source_candidates`.

It also owns the per-workflow "Show every relaxed site" choice: the downstream
workflows list the pinned sites by default and every eligible relaxed site when
that choice is on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from uuid import UUID

from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, ProvenanceRecord, Structure
from mufinder.domain.text import space_group_text
from mufinder.domain.workflows import stage_spec
from mufinder.persistence.codec import to_jsonable, uuid_or_none
from mufinder.persistence.migrations import SUMMARY_PIN_KEYS
from mufinder.science.spglib_compat import SYMMETRY_TOLERANCE_ANG, host_symmetry
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_summary import muon_relaxation_job_for_row
from mufinder.services.study_findings import FINGERPRINT_KEY, SUBJECT_KEY, input_fingerprint
from mufinder.services.source_candidates import (
    QuantumSourceCandidate,
    charge_state_for_job,
    coerce_fractional_triplet,
    eligible_quantum_source_candidates,
    host_muon_position_from_relaxed_structure,
)

#: Charge states the summary keeps a panel (and a snapshot) for, in display order.
SUMMARY_CHARGE_STATES = (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE)

#: ``ui_state`` key of the per-workflow "Show every relaxed site" choices.
SHOW_EVERY_RELAXED_SITE_KEY = "downstream_show_every_relaxed_site"

#: Workflow identifiers of the downstream pages that read the summary.
QUANTUM_CORRECTIONS_SCOPE = "quantum_corrections"
HYPERFINE_COUPLING_SCOPE = "hyperfine_coupling"
ENERGY_BARRIERS_SCOPE = "energy_barriers"
MAGNETIC_FIELDS_SCOPE = "magnetic_fields"

#: Notice a downstream page shows when no charge state has a pin.
NO_PINNED_SITES_NOTICE = (
    "No muon sites are pinned to the Muon Sites summary yet. Pin the distinct "
    "sites from a clustered analysis, or show every relaxed site."
)


@dataclass(frozen=True, slots=True)
class MuonSitesEmptyState:
    """Next-step route, action label and guidance for an unpinned summary card."""

    route: str
    button_label: str
    placeholder: str


def _latest_runs_by_job(document: ProjectDocument) -> dict[UUID, CalculationRun]:
    latest: dict[UUID, CalculationRun] = {}
    for run in document.runs.values():
        if run.job_id is None:
            continue
        previous = latest.get(run.job_id)
        if previous is None or run.run_index > previous.run_index:
            latest[run.job_id] = run
    return latest


def _row_has_usable_completed_relaxation(
    document: ProjectDocument,
    latest_runs: Mapping[UUID, CalculationRun],
    job_id: UUID,
    entry: Mapping[str, object],
) -> bool:
    run = latest_runs.get(job_id)
    if run is None or run.result_id is None or run.convergence_achieved is False:
        return False
    result = document.results.get(run.result_id)
    if result is None or not result.derived_structure_ids:
        return False
    structure = document.structures.get(result.derived_structure_ids[0])
    if structure is None:
        return False
    if (
        isinstance(result.data, dict)
        and coerce_fractional_triplet(result.data.get("muon_final_fractional_position_host"))
        is not None
    ):
        return True
    return host_muon_position_from_relaxed_structure(structure, entry) is not None


def _build_empty_state(
    charge_state: str,
    *,
    has_completed: bool,
    has_starts: bool,
    generation_route: str,
    relaxations_route: str,
    analysis_route: str,
) -> MuonSitesEmptyState:
    label = muon_charge_state_label(charge_state)
    if has_completed:
        return MuonSitesEmptyState(
            route=analysis_route,
            button_label="Go to Analysis →",
            placeholder=(
                f"No {label} analysis is pinned yet. Group completed {label} "
                "relaxations under Muon Sites > Analysis, then choose 'Pin to summary'."
            ),
        )
    if has_starts:
        return MuonSitesEmptyState(
            route=relaxations_route,
            button_label="Go to Relaxations →",
            placeholder=(
                f"No completed {label} relaxations exist yet. Stage and run {label} "
                "relaxations under Muon Sites > Relaxations."
            ),
        )
    return MuonSitesEmptyState(
        route=generation_route,
        button_label="Go to Generation →",
        placeholder=(
            "No starting positions exist for this host yet. Generate candidate sites "
            f"under Muon Sites > Generation, then stage {label} relaxations."
        ),
    )


def muon_sites_summary_empty_states(
    document: ProjectDocument | None,
    charge_states: Sequence[str] = SUMMARY_CHARGE_STATES,
) -> dict[str, MuonSitesEmptyState]:
    """Return the next-step empty-card state for each charge state in ``charge_states``.

    Indexes latest runs once in O(N) and stops checking a charge state as soon as
    the first usable completed relaxation (matching Analysis eligibility) is found.
    """

    requested = list(charge_states)
    if not requested:
        return {}
    generation_route = stage_spec(WorkflowStage.MUON_GENERATION).route_key
    relaxations_route = stage_spec(WorkflowStage.MUON_RELAXATION).route_key
    analysis_route = stage_spec(WorkflowStage.SITE_ANALYSIS).route_key
    canonical_for = {
        state: canonical_charge_state(state) or POSITIVE_MUON_CHARGE_STATE for state in requested
    }

    host_id = document.project.host_structure_id if document is not None else None
    completed_states: set[str] = set()
    has_starts = False

    if document is not None and host_id is not None:
        pending = set(canonical_for.values())
        latest_runs: dict[UUID, CalculationRun] | None = None
        for definition in document.calculations.values():
            if definition.workflow_stage != WorkflowStage.MUON_RELAXATION:
                continue
            if host_id not in definition.input_structure_ids:
                continue
            configuration = definition.parameters.get("configuration")
            rows = configuration.get("rows") if isinstance(configuration, Mapping) else None
            if not isinstance(rows, list):
                continue
            for entry in rows:
                if not isinstance(entry, Mapping):
                    continue
                label = str(entry.get("label", "")).strip()
                if not label:
                    continue
                has_starts = True
                row_charge_state = (
                    canonical_charge_state(str(entry.get("charge_state") or ""))
                    or POSITIVE_MUON_CHARGE_STATE
                )
                if row_charge_state not in pending:
                    continue
                job = muon_relaxation_job_for_row(document, definition, label, row_charge_state)
                if job is None or job.status != JobStatus.COMPLETED:
                    continue
                if latest_runs is None:
                    latest_runs = _latest_runs_by_job(document)
                if _row_has_usable_completed_relaxation(document, latest_runs, job.id, entry):
                    completed_states.add(row_charge_state)
                    pending.discard(row_charge_state)
                    if not pending:
                        break
            if not pending:
                break
        if pending and not has_starts:
            has_starts = any(
                site.source_structure_id is None or site.source_structure_id == host_id
                for site in document.sites.values()
            )

    return {
        state: _build_empty_state(
            canonical,
            has_completed=canonical in completed_states,
            has_starts=has_starts,
            generation_route=generation_route,
            relaxations_route=relaxations_route,
            analysis_route=analysis_route,
        )
        for state, canonical in canonical_for.items()
    }


def muon_sites_summary_empty_state(
    document: ProjectDocument | None,
    charge_state: str,
) -> MuonSitesEmptyState:
    """Return the next-step empty-card action and placeholder for ``charge_state``.

    Routes to ``Generation`` when no starting positions exist on the active host,
    to ``Relaxations`` when starts exist without usable completed relaxations for
    ``charge_state``, and to ``Analysis`` once a usable completed relaxation exists.
    """

    return muon_sites_summary_empty_states(document, (charge_state,))[charge_state]


# --- snapshots ------------------------------------------------------------------


def muon_sites_summary_snapshots(document: ProjectDocument | None) -> dict[str, object]:
    """Return the stored pins keyed by charge state (empty when none)."""

    if document is None:
        return {}
    raw = document.project.muon_sites_summary
    return raw if isinstance(raw, dict) else {}


def store_muon_sites_summary_snapshot(
    document: ProjectDocument | None,
    charge_state: str,
    snapshot: Mapping[str, object] | None,
) -> None:
    """Store ``snapshot`` as ``charge_state``'s pin, or remove the pin for ``None``.

    Only the pin's :data:`~mufinder.persistence.migrations.SUMMARY_PIN_KEYS`
    are kept. The stopping sites are then reconciled, which sets ``pinned`` on
    the pinned analysis's records and clears it on the others.
    """

    if document is None:
        return
    # Deferred: ``stopping_sites`` imports this module.
    from mufinder.services.stopping_sites import reconcile_stopping_sites

    snapshots = dict(muon_sites_summary_snapshots(document))
    if snapshot is None:
        snapshots.pop(charge_state, None)
    else:
        serialized = to_jsonable(
            {key: snapshot[key] for key in SUMMARY_PIN_KEYS if key in snapshot}
        )
        if isinstance(serialized, dict):
            snapshots[charge_state] = serialized
    document.project.muon_sites_summary = snapshots
    reconcile_stopping_sites(document)


def unpin_muon_sites(document: ProjectDocument | None, charge_state: str) -> bool:
    """Remove ``charge_state``'s pin; return whether it had one."""

    key = str(charge_state)
    if key not in muon_sites_summary_snapshots(document):
        return False
    store_muon_sites_summary_snapshot(document, key, None)
    return True


def validated_muon_sites_summary_snapshot(
    document: ProjectDocument | None,
    charge_state: str,
) -> dict[str, object] | None:
    """Return ``charge_state``'s pin with its pinned sites, while it describes the active host.

    The result is the stored pin (analysis id and name, host, grouping) with
    ``sites``: the pinned records in rank order, each as ``cluster_index``,
    ``fractional_position``, ``relative_energy_ev``, ``wyckoff_label`` and
    ``representative_job_id``. Positions are fractional in the analysed host's
    cell, so the pin is hidden (``None``) once a different host is active, as
    well as when it is missing or has no pinned sites.
    """

    pin = _validated_pin(document, charge_state)
    if pin is None:
        return None
    sites = [
        {
            "cluster_index": site.cluster_index,
            "fractional_position": list(site.fractional_position),
            "relative_energy_ev": site.relative_energy_ev,
            "wyckoff_label": site.wyckoff_label,
            "representative_job_id": (
                None if site.representative_job_id is None else str(site.representative_job_id)
            ),
        }
        for site in pinned_muon_sites(document, charge_state)
    ]
    if not sites:
        return None
    return {**pin, "sites": sites}


def _validated_pin(document: ProjectDocument | None, charge_state: str) -> dict[str, object] | None:
    if document is None:
        return None
    pin = muon_sites_summary_snapshots(document).get(charge_state)
    if not isinstance(pin, dict):
        return None
    host_id = document.project.host_structure_id
    if str(pin.get("host_structure_id", "")) != ("" if host_id is None else str(host_id)):
        return None
    return pin


def muon_site_wyckoff_labels(result: Mapping[str, object]) -> dict[int, str]:
    """Return the Wyckoff label per cluster index of a clustering result."""

    labels: dict[int, str] = {}
    raw = result.get("wyckoff_assignments")
    if not isinstance(raw, list):
        return labels
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        try:
            cluster_index = int(entry.get("cluster_index", 0))
        except (TypeError, ValueError):
            continue
        match = entry.get("match")
        if cluster_index > 0 and isinstance(match, Mapping):
            label = str(match.get("label", "")).strip()
            if label:
                labels[cluster_index] = label
    return labels


#: Name of each relaxed-site grouping method, keyed as the workspace's clustering stores it.
_GROUPING_METHOD_NAMES = {
    "connected": "Connected components",
    "hier": "Hierarchical",
    "kmeans": "K-means",
}


def relaxed_site_grouping(
    clustering: Mapping[str, object], host_structure: Structure | None
) -> dict[str, object]:
    """Return how a workspace's relaxed sites were grouped: method, tolerances, symmetry.

    The method's own setting is kept (the distance tolerance for connected
    components, ``t`` for hierarchical, ``k`` for k-means), with the Wyckoff
    matching tolerance and the host's space group at the one symmetry
    tolerance the grouping uses. A clustering applied with its grouping
    recorded (``clustering["grouping"]``, written when the grouping is
    applied) returns that record, so a host refreshed afterwards does not
    change the symmetry the grouping is said to have used.
    """

    recorded = clustering.get("grouping")
    if isinstance(recorded, Mapping) and recorded.get("method"):
        return dict(recorded)
    method = str(clustering.get("method", "connected") or "connected")
    grouping: dict[str, object] = {"method": method}
    setting_key = {
        "connected": "connected_tolerance_ang",
        "hier": "hierarchical_t",
        "kmeans": "kmeans_k",
    }.get(method)
    if setting_key is not None and clustering.get(setting_key) is not None:
        grouping[setting_key] = clustering[setting_key]
    if clustering.get("wyckoff_match_tolerance_ang") is not None:
        grouping["wyckoff_match_tolerance_ang"] = clustering["wyckoff_match_tolerance_ang"]
    grouping["symmetry_tolerance_ang"] = SYMMETRY_TOLERANCE_ANG
    if host_structure is not None and host_structure.species:
        symmetry = host_symmetry(host_structure, symprec=SYMMETRY_TOLERANCE_ANG)
        grouping["space_group_symbol"] = symmetry.symbol
        grouping["space_group_number"] = symmetry.number
        grouping["symmetry_operation_count"] = symmetry.operation_count
    return grouping


def grouping_method_text(grouping: Mapping[str, object]) -> str:
    """Return the grouping method and its tolerances in one line.

    For example ``"Connected components within 0.25 Å, Wyckoff tolerance 0.25 Å"``.
    """

    method = str(grouping.get("method", ""))
    text = _GROUPING_METHOD_NAMES.get(method, method or "Unknown method")
    if method == "connected" and grouping.get("connected_tolerance_ang") is not None:
        text += f" within {float(grouping['connected_tolerance_ang']):g} Å"  # type: ignore[arg-type]
    elif method == "hier" and grouping.get("hierarchical_t") is not None:
        text += f", t = {float(grouping['hierarchical_t']):g}"  # type: ignore[arg-type]
    elif method == "kmeans" and grouping.get("kmeans_k") is not None:
        text += f", k = {int(grouping['kmeans_k'])}"  # type: ignore[call-overload]
    if grouping.get("wyckoff_match_tolerance_ang") is not None:
        tolerance = float(grouping["wyckoff_match_tolerance_ang"])  # type: ignore[arg-type]
        text += f", Wyckoff tolerance {tolerance:g} Å"
    return text


def grouping_symmetry_text(grouping: Mapping[str, object], *, plain: bool = False) -> str | None:
    """Return the space group the grouping used and its tolerance, or ``None`` when not recorded.

    For example ``"P4₂/mnm (16 ops), tolerance 0.001 Å"``. ``plain`` keeps
    spglib's symbol as it is (``P4_2/mnm``), for files written in ASCII.
    """

    if "space_group_symbol" not in grouping or grouping.get("symmetry_tolerance_ang") is None:
        return None
    tolerance = float(grouping["symmetry_tolerance_ang"])  # type: ignore[arg-type]
    symbol = grouping.get("space_group_symbol")
    if not symbol:
        return f"no symmetry detected (P1), tolerance {tolerance:g} Å"
    shown = str(symbol) if plain else space_group_text(str(symbol))
    operations = grouping.get("symmetry_operation_count") or 1
    return f"{shown} ({operations} ops), tolerance {tolerance:g} Å"


def grouping_summary(grouping: Mapping[str, object]) -> str:
    """Return the grouping method, its tolerances and the symmetry in one line."""

    symmetry = grouping_symmetry_text(grouping)
    method = grouping_method_text(grouping)
    return f"{method}, {symmetry}" if symmetry else method


def workspace_job_ids(workspace: Mapping[str, object]) -> list[UUID]:
    """Return the ids of the relaxations a workspace groups, skipping any that are not ids."""

    raw = workspace.get("job_ids")
    job_ids = [uuid_or_none(value) for value in (raw if isinstance(raw, list) else [])]
    return [job_id for job_id in job_ids if job_id is not None]


def analysis_workspace_created_record(workspace: Mapping[str, object]) -> ProvenanceRecord:
    """Return the provenance record of a new relaxation analysis workspace."""

    name = str(workspace.get("name", "")).strip() or "Analysis workspace"
    charge_state = canonical_charge_state(workspace.get("charge_state"))
    job_ids = workspace_job_ids(workspace)
    return ProvenanceRecord(
        action="create_analysis_workspace",
        workflow_stage=WorkflowStage.SITE_ANALYSIS,
        actor="user",
        description=f"Created analysis workspace '{name}'",
        parameters={
            "workspace_id": str(workspace.get("id", "")),
            "workspace_name": name,
            "charge_state": charge_state,
            "charge_state_label": muon_charge_state_label(charge_state) if charge_state else None,
            "relaxation_count": len(job_ids),
        },
        input_entity_ids=job_ids,
    )


def relaxed_sites_grouped_record(
    workspace: Mapping[str, object], host_structure: Structure | None
) -> ProvenanceRecord | None:
    """Return the finding of a grouping applied to a workspace, or ``None`` without one.

    The record lists the distinct sites in energy order, with what the Journal's
    card shows for each. Its fingerprint is the relaxations grouped, how, and the
    sites they gave, so regrouping after a relaxation was run again is a new finding.
    """

    clustering = workspace.get("clustering")
    result = clustering.get("result") if isinstance(clustering, Mapping) else None
    clusters = result.get("clusters") if isinstance(result, Mapping) else None
    labels = result.get("cluster_labels") if isinstance(result, Mapping) else None
    if not isinstance(clustering, Mapping) or not isinstance(clusters, list):
        return None
    name = str(workspace.get("name", "")).strip() or "Analysis workspace"
    grouping = relaxed_site_grouping(clustering, host_structure)
    job_ids = workspace_job_ids(workspace)
    charge_state = canonical_charge_state(workspace.get("charge_state"))
    sites = ranked_distinct_sites(result)
    return ProvenanceRecord(
        action="sites_grouped",
        workflow_stage=WorkflowStage.SITE_ANALYSIS,
        actor="user",
        description=f"Grouped the relaxed sites of analysis workspace '{name}'",
        parameters={
            "workspace_id": str(workspace.get("id", "")),
            "workspace_name": name,
            "site_count": len(labels) if isinstance(labels, list) else None,
            "distinct_site_count": len(clusters),
            "charge_state": charge_state,
            "charge_state_label": muon_charge_state_label(charge_state) if charge_state else None,
            "sites": sites,
            "grouping": grouping,
            "grouping_summary": grouping_summary(grouping),
            SUBJECT_KEY: str(workspace.get("id", "")),
            FINGERPRINT_KEY: input_fingerprint(
                str(workspace.get("id", "")), sorted(job_ids, key=str), grouping, sites
            ),
        },
        input_entity_ids=job_ids,
    )


def summary_export_header_lines(snapshot: Mapping[str, object]) -> list[str]:
    """Return the comment lines an exported summary CIF starts with: its source and grouping."""

    lines = [
        f"Muon sites pinned from the MuFinder analysis "
        f"'{str(snapshot.get('workspace_name', '')).strip() or 'Analysis workspace'}'"
    ]
    grouping = snapshot.get("grouping")
    if isinstance(grouping, Mapping):
        lines.append(f"Grouping: {grouping_method_text(grouping)}")
        symmetry = grouping_symmetry_text(grouping, plain=True)
        if symmetry:
            lines.append(f"Symmetry: {symmetry}")
    return lines


def ranked_distinct_sites(result: Mapping[str, object]) -> list[dict[str, object]]:
    """Return a clustering result's distinct sites, lowest energy first.

    Sites without a relative energy come last, and the cluster index breaks ties.
    """

    clusters = result.get("clusters")
    wyckoff_labels = muon_site_wyckoff_labels(result)
    sites: list[dict[str, object]] = []
    for cluster in clusters if isinstance(clusters, list) else []:
        if not isinstance(cluster, Mapping):
            continue
        try:
            cluster_index = int(cluster.get("cluster_index", 0))
        except (TypeError, ValueError):
            continue
        position = cluster.get("representative_fractional_position")
        if not isinstance(position, (list, tuple)) or len(position) != 3:
            continue
        try:
            fractional = [float(position[0]), float(position[1]), float(position[2])]
        except (TypeError, ValueError):
            continue
        raw_energy = cluster.get("minimum_relative_energy_ev")
        try:
            energy: float | None = None if raw_energy is None else float(raw_energy)
        except (TypeError, ValueError):
            energy = None
        representative = uuid_or_none(cluster.get("representative_job_id"))
        sites.append(
            {
                "cluster_index": cluster_index,
                "fractional_position": fractional,
                "relative_energy_ev": energy,
                "wyckoff_label": wyckoff_labels.get(cluster_index, ""),
                "representative_job_id": None if representative is None else str(representative),
            }
        )
    sites.sort(
        key=lambda site: (
            site["relative_energy_ev"] is None,
            site["relative_energy_ev"] if site["relative_energy_ev"] is not None else 0.0,
            site["cluster_index"],
        )
    )
    return sites


def build_muon_sites_summary_snapshot(
    workspace: Mapping[str, object], host_structure: Structure | None = None
) -> dict[str, object] | None:
    """Return the pin "Pin to Summary" stores for a clustered workspace.

    The pin names the workspace (id and name), its charge state and host, and
    how its sites were grouped (:func:`relaxed_site_grouping`, with the space
    group of ``host_structure``, the workspace's host): the header an exported
    summary starts with. The sites are the workspace's stopping-site records.
    Returns ``None`` when the workspace has no host or no clusters with a
    position.
    """

    # Key the snapshot to the workspace's own host, not the active project host:
    # the cluster positions are fractional coordinates in that host's cell, so
    # validation must hide the pin whenever another host is active.
    host_structure_id = str(workspace.get("host_structure_id", "")).strip()
    if not host_structure_id:
        return None
    clustering = workspace.get("clustering")
    result = clustering.get("result") if isinstance(clustering, Mapping) else None
    clusters = result.get("clusters") if isinstance(result, Mapping) else None
    if not isinstance(result, Mapping) or not isinstance(clusters, list) or not clusters:
        return None
    if not ranked_distinct_sites(result):
        return None
    charge_state = (
        canonical_charge_state(workspace.get("charge_state")) or POSITIVE_MUON_CHARGE_STATE
    )
    return {
        "charge_state": charge_state,
        "workspace_id": str(workspace.get("id", "")),
        "workspace_name": str(workspace.get("name", "")).strip() or "Analysis workspace",
        "host_structure_id": host_structure_id,
        "grouping": relaxed_site_grouping(clustering, host_structure),  # type: ignore[arg-type]
    }


# --- pinned sites ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PinnedMuonSite:
    """One pinned stopping site of a validated pin, in energy-rank order."""

    charge_state: str
    rank: int
    cluster_index: int
    wyckoff_label: str
    relative_energy_ev: float | None
    fractional_position: tuple[float, float, float]
    workspace_id: str
    workspace_name: str
    representative_job_id: UUID | None
    #: The id of the site's :class:`~mufinder.domain.models.StoppingSite` record.
    site_id: UUID | None = None

    @property
    def label(self) -> str:
        """Return the site's display label: ``"4a · cluster 2"`` or ``"Cluster 2"``."""

        if self.wyckoff_label:
            return f"{self.wyckoff_label} · cluster {self.cluster_index}"
        return f"Cluster {self.cluster_index}"

    @property
    def site_label(self) -> str:
        """Return the name a hop gives the site: ``"4a · site 2"`` or ``"Site 2"``."""

        if self.wyckoff_label:
            return f"{self.wyckoff_label} · site {self.cluster_index}"
        return f"Site {self.cluster_index}"


@dataclass(frozen=True, slots=True)
class PinnedQuantumSource:
    """A pinned site and the eligible relaxed source it resolves to."""

    pinned: PinnedMuonSite
    candidate: QuantumSourceCandidate


@dataclass(frozen=True, slots=True)
class PinnedSourceSelection:
    """The pinned sites the downstream workflows list by default.

    ``pinned_charge_states`` are the charge states with a validated pin;
    ``sources`` the pinned sites that resolve to an eligible relaxed site, in
    charge-state then energy-rank order; ``unresolved`` the pinned sites that no
    longer do (the representative's job was reset or deleted, or a legacy
    snapshot's workspace is gone).
    """

    pinned_charge_states: tuple[str, ...]
    sources: tuple[PinnedQuantumSource, ...]
    unresolved: tuple[PinnedMuonSite, ...]

    def keys(self) -> list[str]:
        return [source.candidate.key for source in self.sources]

    def labels_by_key(self) -> dict[str, str]:
        return {source.candidate.key: source.pinned.label for source in self.sources}

    def site_labels_by_key(self) -> dict[str, str]:
        return {source.candidate.key: source.pinned.site_label for source in self.sources}

    def site_names_by_key(
        self, candidates: Sequence[QuantumSourceCandidate], *, hop: bool = False
    ) -> dict[str, str]:
        """Return each candidate's :func:`relaxed_site_name`, pinned or not.

        ``hop`` names the pinned sites as a hop does (``"4a · site 2"``), as
        Energy Barriers shows them.
        """

        pinned = self.site_labels_by_key() if hop else self.labels_by_key()
        return {
            candidate.key: relaxed_site_name(candidate, pinned.get(candidate.key, ""))
            for candidate in candidates
        }


def relaxed_site_name(candidate: QuantumSourceCandidate, summary_name: str = "") -> str:
    """Return the name a relaxed site has without a stopping-site record.

    ``summary_name`` is the site's name on the Muon Sites summary when it is
    pinned (``"4a · cluster 2"``, or ``"4a · site 2"`` in a hop); otherwise the
    site's own label, else its relaxation job's, else its relaxed structure's.
    Hyperfine Coupling and Quantum Corrections name a site by its record
    (:func:`relaxed_site_names`), and use this only for a site with none.
    """

    return summary_name or candidate.site.label or candidate.job.label or candidate.structure.label


def relaxed_site_names(
    document: ProjectDocument | None,
    candidates: Sequence[QuantumSourceCandidate] | None = None,
    *,
    hop: bool = False,
) -> dict[str, str]:
    """Return the name of every eligible relaxed site, by source key.

    Without ``hop``, as Hyperfine Coupling and Quantum Corrections name it: its
    stopping-site record's name (``"4a · site 2"``, or the name given in the
    Site catalogue; see
    :func:`~mufinder.services.stopping_sites.site_record_names`). With ``hop``,
    as Energy Barriers names a path's end: :func:`relaxed_site_name`, a pinned
    site taking the name a hop gives it. The Journal writes with these names.
    """

    if candidates is None:
        candidates = eligible_quantum_source_candidates(document)
    if not hop:
        # Deferred: ``stopping_sites`` imports this module.
        from mufinder.services.stopping_sites import site_record_names

        return site_record_names(document, candidates)
    return pinned_source_selection(document, candidates).site_names_by_key(candidates, hop=True)


def pinned_muon_sites(document: ProjectDocument | None, charge_state: str) -> list[PinnedMuonSite]:
    """Return the pinned stopping sites of ``charge_state``'s validated pin, in rank order.

    They are the records of the pinned analysis marked ``pinned``
    (:func:`~mufinder.services.stopping_sites.pinned_stopping_sites`), so they
    follow the analysis's current grouping. A record whose representative
    relaxation was started again or removed stays listed; downstream it no
    longer resolves (:func:`pinned_source_selection`).
    """

    pin = _validated_pin(document, charge_state)
    if pin is None or document is None:
        return []
    # Deferred: ``stopping_sites`` imports this module.
    from mufinder.services.stopping_sites import pinned_stopping_sites

    workspace_id = str(pin.get("workspace_id", ""))
    workspace_name = str(pin.get("workspace_name", "")).strip() or "Analysis workspace"
    return [
        PinnedMuonSite(
            charge_state=charge_state,
            rank=record.rank,
            cluster_index=record.cluster_index or 0,
            wyckoff_label=record.wyckoff_label,
            relative_energy_ev=record.relative_energy_ev,
            fractional_position=(
                float(record.fractional_position[0]),
                float(record.fractional_position[1]),
                float(record.fractional_position[2]),
            ),
            workspace_id=workspace_id,
            workspace_name=workspace_name,
            representative_job_id=record.representative_job_id,
            site_id=record.id,
        )
        for record in pinned_stopping_sites(document, charge_state, workspace_id)
    ]


def pinned_source_selection(
    document: ProjectDocument | None,
    candidates: Sequence[QuantumSourceCandidate] | None = None,
) -> PinnedSourceSelection:
    """Resolve every validated pin to the eligible relaxed sites it names.

    A pinned site resolves to the eligible candidate whose relaxation job is the
    cluster's representative job and whose charge state matches the pin, so a
    pinned site is offered downstream exactly when
    :func:`~mufinder.services.source_candidates.eligible_quantum_source_candidates`
    would offer its relaxed site. ``candidates`` defaults to that list.
    """

    if candidates is None:
        candidates = eligible_quantum_source_candidates(document)
    by_job_id = {candidate.job.id: candidate for candidate in candidates}
    pinned_charge_states: list[str] = []
    sources: list[PinnedQuantumSource] = []
    unresolved: list[PinnedMuonSite] = []
    seen: set[str] = set()
    for charge_state in SUMMARY_CHARGE_STATES:
        sites = pinned_muon_sites(document, charge_state)
        if not sites:
            continue
        pinned_charge_states.append(charge_state)
        for site in sites:
            candidate = (
                by_job_id.get(site.representative_job_id) if site.representative_job_id else None
            )
            if (
                candidate is None
                or candidate.key in seen
                or _candidate_charge_state(candidate) != charge_state
            ):
                unresolved.append(site)
                continue
            seen.add(candidate.key)
            sources.append(PinnedQuantumSource(pinned=site, candidate=candidate))
    return PinnedSourceSelection(
        pinned_charge_states=tuple(pinned_charge_states),
        sources=tuple(sources),
        unresolved=tuple(unresolved),
    )


def all_pinned_muon_sites(document: ProjectDocument | None) -> list[PinnedMuonSite]:
    """Return every charge state's pinned sites, in ``SUMMARY_CHARGE_STATES`` then rank order."""

    return [
        site
        for charge_state in SUMMARY_CHARGE_STATES
        for site in pinned_muon_sites(document, charge_state)
    ]


def has_pinned_sites(document: ProjectDocument | None) -> bool:
    """Return whether any charge state has a validated pin."""

    return any(pinned_muon_sites(document, charge_state) for charge_state in SUMMARY_CHARGE_STATES)


def pinned_sites_by_representative(
    document: ProjectDocument | None,
) -> dict[tuple[str, UUID], PinnedMuonSite]:
    """Return every validated pinned site keyed by ``(workspace_id, representative_job_id)``.

    The representative relaxation job, not the cluster index, identifies a
    pinned site: re-clustering a workspace renumbers its clusters, so matching
    a live cluster by index could offer a different physical site than the pin.
    Sites with no resolvable job id are left out. Keys follow charge-state then
    energy-rank order.
    """

    pinned: dict[tuple[str, UUID], PinnedMuonSite] = {}
    for charge_state in SUMMARY_CHARGE_STATES:
        for site in pinned_muon_sites(document, charge_state):
            if site.representative_job_id is not None:
                pinned.setdefault((site.workspace_id, site.representative_job_id), site)
    return pinned


# --- "Show every relaxed site" --------------------------------------------------


def show_every_relaxed_site(document: ProjectDocument | None, workflow: str) -> bool:
    """Return whether ``workflow`` lists every eligible relaxed site (default off)."""

    if document is None:
        return False
    raw = document.ui_state.get(SHOW_EVERY_RELAXED_SITE_KEY)
    return bool(raw.get(workflow, False)) if isinstance(raw, Mapping) else False


def set_show_every_relaxed_site(
    document: ProjectDocument | None, workflow: str, enabled: bool
) -> None:
    """Store ``workflow``'s "Show every relaxed site" choice in the project."""

    if document is None:
        return
    raw = document.ui_state.get(SHOW_EVERY_RELAXED_SITE_KEY)
    choices = dict(raw) if isinstance(raw, Mapping) else {}
    choices[workflow] = bool(enabled)
    document.ui_state[SHOW_EVERY_RELAXED_SITE_KEY] = choices


def pinned_sites_notice(selection: PinnedSourceSelection, charge_states: Sequence[str]) -> str:
    """Return the notice a downstream page shows above its pinned-site list.

    Empty when every charge state in ``charge_states`` (those with eligible
    relaxed sites) has a pin and every pinned site resolves.
    """

    missing = [
        state
        for state in SUMMARY_CHARGE_STATES
        if state in charge_states and state not in selection.pinned_charge_states
    ]
    parts: list[str] = []
    if not selection.pinned_charge_states:
        parts.append(NO_PINNED_SITES_NOTICE)
    elif missing:
        labels = " or ".join(muon_charge_state_label(state) for state in missing)
        parts.append(f"No {labels} sites are pinned; show every relaxed site to include them.")
    if selection.unresolved:
        count = len(selection.unresolved)
        state = (
            "site is no longer an eligible relaxed site (its relaxation was"
            if count == 1
            else "sites are no longer eligible relaxed sites (their relaxations were"
        )
        parts.append(
            f"{count} pinned {state} started again or removed); re-pin the analysis to refresh the summary."
        )
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class DownstreamSiteScope:
    """Which relaxed sites one downstream workflow lists, and why.

    By default the workflow lists the pinned sites (``selection``) plus any
    source it already tracks, so a configured or submitted row never vanishes;
    with ``show_every_site`` it lists every eligible relaxed site.
    """

    show_every_site: bool
    selection: PinnedSourceSelection
    notice: str

    def scoped_candidates(
        self,
        candidates: Sequence[QuantumSourceCandidate],
        *,
        keep_keys: Sequence[str] = (),
    ) -> list[QuantumSourceCandidate]:
        """Return the listed sources: pinned ones first, then kept extras."""

        if self.show_every_site:
            return list(candidates)
        eligible = {candidate.key for candidate in candidates}
        pinned = [
            source.candidate
            for source in self.selection.sources
            if source.candidate.key in eligible
        ]
        pinned_keys = {candidate.key for candidate in pinned}
        keep = set(keep_keys)
        extras = [
            candidate
            for candidate in candidates
            if candidate.key in keep and candidate.key not in pinned_keys
        ]
        return pinned + extras

    def pinned_label(self, key: str) -> str:
        """Return ``key``'s summary label while pinned sites are listed, else ``""``."""

        if self.show_every_site:
            return ""
        return self.selection.labels_by_key().get(key, "")

    def pinned_site_label(self, key: str) -> str:
        """Return the name a hop gives pinned site ``key``, else ``""``; the same in both lists."""

        return self.selection.site_labels_by_key().get(key, "")

    def site_name(self, candidate: QuantumSourceCandidate) -> str:
        """Return :func:`relaxed_site_name` of ``candidate`` as this page lists it."""

        return relaxed_site_name(candidate, self.pinned_label(candidate.key))

    def hop_site_name(self, candidate: QuantumSourceCandidate) -> str:
        """Return :func:`relaxed_site_name` of ``candidate`` as a hop on this page names it."""

        return relaxed_site_name(candidate, self.pinned_site_label(candidate.key))


def downstream_site_scope(
    document: ProjectDocument | None,
    workflow: str,
    candidates: Sequence[QuantumSourceCandidate] | None = None,
) -> DownstreamSiteScope:
    """Return ``workflow``'s site scope over ``candidates`` (default: every eligible site)."""

    if candidates is None:
        candidates = eligible_quantum_source_candidates(document)
    selection = pinned_source_selection(document, candidates)
    charge_states = {_candidate_charge_state(candidate) for candidate in candidates}
    return DownstreamSiteScope(
        show_every_site=show_every_relaxed_site(document, workflow),
        selection=selection,
        notice=pinned_sites_notice(selection, [state for state in charge_states if state]),
    )


# --- helpers ----------------------------------------------------------------------


def _candidate_charge_state(candidate: QuantumSourceCandidate) -> str | None:
    return charge_state_for_job(candidate.job)


__all__ = [
    "DownstreamSiteScope",
    "downstream_site_scope",
    "ENERGY_BARRIERS_SCOPE",
    "HYPERFINE_COUPLING_SCOPE",
    "MAGNETIC_FIELDS_SCOPE",
    "MuonSitesEmptyState",
    "NO_PINNED_SITES_NOTICE",
    "QUANTUM_CORRECTIONS_SCOPE",
    "SHOW_EVERY_RELAXED_SITE_KEY",
    "SUMMARY_CHARGE_STATES",
    "PinnedMuonSite",
    "PinnedQuantumSource",
    "PinnedSourceSelection",
    "analysis_workspace_created_record",
    "build_muon_sites_summary_snapshot",
    "grouping_method_text",
    "relaxed_site_name",
    "relaxed_site_names",
    "relaxed_sites_grouped_record",
    "grouping_summary",
    "grouping_symmetry_text",
    "relaxed_site_grouping",
    "summary_export_header_lines",
    "muon_site_wyckoff_labels",
    "muon_sites_summary_empty_state",
    "muon_sites_summary_empty_states",
    "muon_sites_summary_snapshots",
    "has_pinned_sites",
    "pinned_sites_by_representative",
    "pinned_muon_sites",
    "pinned_source_selection",
    "pinned_sites_notice",
    "ranked_distinct_sites",
    "set_show_every_relaxed_site",
    "show_every_relaxed_site",
    "store_muon_sites_summary_snapshot",
    "unpin_muon_sites",
    "validated_muon_sites_summary_snapshot",
    "workspace_job_ids",
]
