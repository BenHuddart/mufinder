"""Behaviour tests for the durable stopping-site records in :mod:`mufinder.services.stopping_sites`."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    CalculationDefinition,
    Job,
)
from mufinder.services.muon_sites_summary import (
    store_muon_sites_summary_snapshot,
    unpin_muon_sites,
)
from mufinder.services.source_candidates import eligible_quantum_source_candidates
from mufinder.services.stopping_sites import (
    STALE_REGROUPED_REASON,
    STALE_REPRESENTATIVE_REASON,
    SiteUseKind,
    default_cluster_site_name,
    pinned_stopping_sites,
    reconcile_after_relaxation_change,
    reconcile_stopping_sites,
    rename_stopping_site,
    set_site_notes,
    site_usage,
    stopping_site_by_key,
    stopping_sites,
)
from tests.support.muon_sites import (
    host_project,
    ClusterSpec,
    add_relaxed_muon_site,
    bind_muon_relaxation_row,
    clustered_workspace,
    relaxation_job_id,
    store_workspaces,
    two_site_project,
)
from tests.support.structures import host_structure


@pytest.fixture
def project(tmp_path: Path):
    return host_project(tmp_path, "Sites")


def _clusters(doc):
    return [
        record
        for record in stopping_sites(doc)
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
    ]


def _singles(doc):
    return [
        record
        for record in stopping_sites(doc)
        if record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
    ]


def _key(doc, site) -> str:
    (candidate,) = [c for c in eligible_quantum_source_candidates(doc) if c.site.id == site.id]
    return candidate.key


def _pin(doc, workspace) -> None:
    store_muon_sites_summary_snapshot(
        doc,
        str(workspace["charge_state"]),
        {"workspace_id": workspace["id"], "host_structure_id": workspace["host_structure_id"]},
    )


def _use_in_hyperfine(doc, key: str) -> CalculationDefinition:
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters={"configuration": {"sources": [{"key": key, "label": "Row A"}]}},
    )
    doc.calculations[definition.id] = definition
    return definition


def _regroup(doc, workspace, clusters) -> None:
    regrouped = clustered_workspace(doc.structures[doc.project.host_structure_id], clusters)
    workspace["clustering"] = regrouped["clustering"]
    store_workspaces(doc, workspace)


def test_default_names_read_the_wyckoff_label_and_the_rank() -> None:
    assert default_cluster_site_name("8c", 1) == "8c · site 1"
    assert default_cluster_site_name("", 3) == "Site 3"


def test_each_cluster_and_each_ungrouped_relaxation_has_one_record(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)

    clusters = _clusters(doc)
    (single,) = _singles(doc)

    assert [record.name for record in clusters] == ["8c · site 1", "4b · site 2"]
    assert [record.cluster_index for record in clusters] == [1, 2]
    assert [record.representative_job_id for record in clusters] == [
        relaxation_job_id(doc, low_a),
        relaxation_job_id(doc, high),
    ]
    assert [record.source_key for record in clusters] == [_key(doc, low_a), _key(doc, high)]
    assert all(str(record.workspace_id) == workspace["id"] for record in clusters)
    assert all(record.host_structure_id == host.id for record in clusters)
    assert [record.stale_reason for record in clusters] == ["", ""]
    assert single.representative_site_id == low_b.id
    assert single.name == "low_b"
    assert single.workspace_id is None
    assert reconcile_stopping_sites(doc) == set()


def test_regrouping_keeps_a_record_s_id_custom_name_and_notes(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)
    first, second = _clusters(doc)
    assert rename_stopping_site(doc, first.id, "Interstitial A")
    assert set_site_notes(doc, first.id, "Near the O plane")

    _regroup(
        doc,
        workspace,
        [
            ClusterSpec(5, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.4, "4b"),
            ClusterSpec(3, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
        ],
    )

    renamed, other = _clusters(doc)
    assert (renamed.id, renamed.name, renamed.notes) == (
        first.id,
        "Interstitial A",
        "Near the O plane",
    )
    assert renamed.cluster_index == 3
    assert (other.id, other.name, other.cluster_index) == (second.id, "4b · site 2", 5)
    assert other.relative_energy_ev == pytest.approx(0.4)

    assert rename_stopping_site(doc, first.id, "  ")
    assert doc.stopping_sites[first.id].name == "8c · site 1"


def test_a_record_follows_its_position_when_its_representative_leaves(project) -> None:
    _service, doc, host = project
    _low_a, low_b, high, workspace = two_site_project(doc, host)
    first, _second = _clusters(doc)

    _regroup(
        doc,
        workspace,
        [
            ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
    )

    moved = doc.stopping_sites[first.id]
    assert moved.representative_job_id == relaxation_job_id(doc, low_b)
    assert moved.source_key == _key(doc, low_b)
    assert moved.fractional_position == pytest.approx([0.26, 0.25, 0.25])


def test_two_clusters_that_swap_order_keep_their_records(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)
    by_job = {record.representative_job_id: record.id for record in _clusters(doc)}

    _regroup(
        doc,
        workspace,
        [
            ClusterSpec(1, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.0, "4b"),
            ClusterSpec(2, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.3, "8c"),
        ],
    )

    for record in _clusters(doc):
        assert record.id == by_job[record.representative_job_id]
    assert [record.name for record in _clusters(doc)] == ["4b · site 1", "8c · site 2"]


def test_a_reset_representative_leaves_its_record_stale_and_pinned(project) -> None:
    _service, doc, host = project
    low_a, _low_b, _high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    job = doc.jobs[relaxation_job_id(doc, low_a)]
    key = _key(doc, low_a)

    job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(doc, [job])

    first = _clusters(doc)[0]
    assert first.stale_reason == STALE_REPRESENTATIVE_REASON
    assert first.pinned
    assert first.source_key == key
    assert len(pinned_stopping_sites(doc, POSITIVE_MUON_CHARGE_STATE, workspace["id"])) == 2


def test_only_muon_relaxation_changes_reconcile(project) -> None:
    _service, doc, host = project
    two_site_project(doc, host)
    doc.stopping_sites.clear()

    reconcile_after_relaxation_change(doc, [Job(workflow_stage=WorkflowStage.HYPERFINE_COUPLING)])
    assert doc.stopping_sites == {}

    reconcile_after_relaxation_change(doc, [Job(workflow_stage=WorkflowStage.MUON_RELAXATION)])
    assert len(doc.stopping_sites) == 3


def test_a_record_dropped_by_regrouping_stays_stale_while_a_row_uses_it(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["job_ids"] = sorted(
        str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
    )
    store_workspaces(doc, workspace)
    high_record = next(
        r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
    )
    definition = _use_in_hyperfine(doc, high_record.source_key)
    assert site_usage(doc, high_record)[0].kind == SiteUseKind.HYPERFINE_COUPLING
    assert site_usage(doc, high_record)[0].owner == str(definition.id)

    _regroup(doc, workspace, [ClusterSpec(1, relaxation_job_id(doc, low_a))])

    kept = doc.stopping_sites[high_record.id]
    assert kept.stale_reason == STALE_REGROUPED_REASON
    assert not kept.pinned
    assert stopping_site_by_key(doc, high_record.source_key) is kept

    doc.calculations.pop(definition.id)
    reconcile_stopping_sites(doc)
    assert high_record.id not in doc.stopping_sites


def test_an_unused_record_dropped_by_regrouping_is_removed(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["job_ids"] = sorted(
        str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
    )
    store_workspaces(doc, workspace)
    assert _singles(doc) == []

    _regroup(doc, workspace, [ClusterSpec(1, relaxation_job_id(doc, low_a))])

    assert [record.representative_job_id for record in stopping_sites(doc)] == [
        relaxation_job_id(doc, low_a)
    ]


def test_a_single_relaxation_leaves_and_returns_with_its_workspace(project) -> None:
    _service, doc, host = project
    _low_a, low_b, _high, workspace = two_site_project(doc, host)
    (single,) = _singles(doc)
    rename_stopping_site(doc, single.id, "Lone site")

    store_workspaces(doc)

    assert _clusters(doc) == []
    by_site = {record.representative_site_id: record for record in _singles(doc)}
    assert len(by_site) == 3
    assert by_site[low_b.id].id == single.id
    assert by_site[low_b.id].name == "Lone site"
    assert [record.rank for record in _singles(doc)] == [1, 2, 3]

    store_workspaces(doc, workspace)
    assert [record.id for record in _singles(doc)] == [single.id]


def test_pinning_marks_the_analysis_s_records_and_unpinning_clears_them(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)

    _pin(doc, workspace)
    assert [record.pinned for record in _clusters(doc)] == [True, True]
    assert not _singles(doc)[0].pinned

    unpin_muon_sites(doc, POSITIVE_MUON_CHARGE_STATE)
    assert [record.pinned for record in stopping_sites(doc)] == [False, False, False]


def test_two_analyses_of_the_same_relaxations_have_their_own_records(project) -> None:
    _service, doc, host = project
    low_a, _low_b, _high, workspace = two_site_project(doc, host)
    copy = {
        **clustered_workspace(host, [ClusterSpec(1, relaxation_job_id(doc, low_a))]),
        "name": "Copy",
    }
    store_workspaces(doc, workspace, copy)
    _pin(doc, copy)

    owners = [str(record.workspace_id) for record in _clusters(doc)]
    assert owners == [workspace["id"], workspace["id"], copy["id"]]
    preferred = stopping_site_by_key(doc, _key(doc, low_a))
    assert preferred is not None and str(preferred.workspace_id) == copy["id"]


def test_another_host_s_records_are_hidden_but_kept(project) -> None:
    service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    other = host_structure()
    service.add_structure(doc, other)

    doc.project.host_structure_id = other.id

    assert _clusters(doc) == []
    assert len([r for r in stopping_sites(doc, all_hosts=True) if r.workspace_id]) == 2
    assert all(
        str(r.workspace_id) == workspace["id"]
        for r in stopping_sites(doc, all_hosts=True)
        if r.workspace_id
    )


def test_a_pin_on_a_missing_or_ungrouped_analysis_is_dropped(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    doc.project.muon_sites_summary["muonium"] = {"workspace_id": str(uuid4())}

    reconcile_stopping_sites(doc)

    assert list(doc.project.muon_sites_summary) == [POSITIVE_MUON_CHARGE_STATE]
    workspace["clustering"] = {}
    store_workspaces(doc, workspace)
    assert doc.project.muon_sites_summary == {}


def test_a_key_a_record_leaves_behind_stays_while_a_row_uses_it(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["job_ids"] = sorted(
        str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
    )
    store_workspaces(doc, workspace)
    _pin(doc, workspace)
    first = _clusters(doc)[0]
    old_key = first.source_key
    _use_in_hyperfine(doc, old_key)

    _regroup(
        doc,
        workspace,
        [
            ClusterSpec(1, relaxation_job_id(doc, low_b), (0.25, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
    )

    followed = doc.stopping_sites[first.id]
    assert followed.source_key == _key(doc, low_b)
    assert followed.pinned
    left = stopping_site_by_key(doc, old_key)
    assert left is not None and left.id != first.id
    assert left.stale_reason == STALE_REGROUPED_REASON
    assert not left.pinned
    assert reconcile_stopping_sites(doc) == set()


def _bound_project(doc, host):
    low_a, low_b, high, workspace = two_site_project(doc, host)
    for site in (low_a, low_b, high):
        bind_muon_relaxation_row(
            doc, site, doc.jobs[relaxation_job_id(doc, site)], POSITIVE_MUON_CHARGE_STATE
        )
    workspace["job_ids"] = sorted(
        str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
    )
    result = workspace["clustering"]["result"]
    result["cluster_labels"] = [1, 1, 2]  # Energy order: low_a, low_b, high.
    for cluster in result["clusters"]:
        cluster["representative_index"] = 0 if cluster["cluster_index"] == 1 else 2
    return low_a, low_b, high, workspace


def test_cluster_members_come_from_the_grouped_labels(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = _bound_project(doc, host)

    store_workspaces(doc, workspace)

    first, second = _clusters(doc)
    assert first.member_job_ids == [relaxation_job_id(doc, low_a), relaxation_job_id(doc, low_b)]
    assert second.member_job_ids == [relaxation_job_id(doc, high)]


def test_cluster_members_fall_back_to_the_representative_when_the_order_moved(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = _bound_project(doc, host)
    # ``high`` re-relaxed lower than ``low_a``: the energy order no longer matches the labels.
    result = workspace["clustering"]["result"]
    for cluster in result["clusters"]:
        cluster["representative_index"] = 1 if cluster["cluster_index"] == 1 else 0

    store_workspaces(doc, workspace)

    first, second = _clusters(doc)
    assert first.member_job_ids == [relaxation_job_id(doc, low_a)]
    assert second.member_job_ids == [relaxation_job_id(doc, high)]


def test_a_zero_tolerance_matches_only_the_same_position(project) -> None:
    _service, doc, host = project
    _low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["clustering"]["method"] = "connected"
    workspace["clustering"]["connected_tolerance_ang"] = 0.0
    store_workspaces(doc, workspace)
    first, _second = _clusters(doc)

    regrouped = clustered_workspace(
        host,
        [
            ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
    )
    workspace["clustering"]["result"] = regrouped["clustering"]["result"]
    store_workspaces(doc, workspace)

    assert first.id not in {record.id for record in _clusters(doc)}


def test_a_relaxation_added_after_grouping_keeps_its_own_record(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = _bound_project(doc, host)
    # ``low_b`` joined after the grouping was applied: label 0, in no cluster.
    result = workspace["clustering"]["result"]
    result["cluster_labels"] = [1, 0, 2]
    store_workspaces(doc, workspace)
    (single,) = _singles(doc)
    rename_stopping_site(doc, single.id, "Late arrival")

    store_workspaces(doc, workspace)

    (kept,) = _singles(doc)
    assert (kept.id, kept.name) == (single.id, "Late arrival")
    assert kept.representative_site_id == low_b.id
    first, second = _clusters(doc)
    assert first.member_job_ids == [relaxation_job_id(doc, low_a)]
    assert second.member_job_ids == [relaxation_job_id(doc, high)]


def test_a_current_record_wins_a_match_over_a_kept_stale_one(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["job_ids"] = sorted(
        str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
    )
    store_workspaces(doc, workspace)
    first = _clusters(doc)[0]
    _use_in_hyperfine(doc, first.source_key)
    _regroup(
        doc,
        workspace,
        [
            ClusterSpec(1, relaxation_job_id(doc, low_b), (0.29, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
    )
    assert stopping_site_by_key(doc, _key(doc, low_a)).id != first.id

    # A third representative nearer the stale record's position than the current one's.
    extra = add_relaxed_muon_site(doc, label="low_c", total_energy=-99.99)
    workspace["job_ids"].append(str(relaxation_job_id(doc, extra)))
    _regroup(
        doc,
        workspace,
        [
            ClusterSpec(1, relaxation_job_id(doc, extra), (0.25, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
    )

    assert doc.stopping_sites[first.id].representative_job_id == relaxation_job_id(doc, extra)


def test_clearing_a_custom_name_restores_the_default_on_a_kept_stale_record(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["job_ids"] = sorted(
        str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
    )
    store_workspaces(doc, workspace)
    high_record = next(
        r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
    )
    _use_in_hyperfine(doc, high_record.source_key)
    rename_stopping_site(doc, high_record.id, "Custom")
    _regroup(doc, workspace, [ClusterSpec(1, relaxation_job_id(doc, low_a))])
    assert doc.stopping_sites[high_record.id].name == "Custom"

    assert rename_stopping_site(doc, high_record.id, "")
    assert doc.stopping_sites[high_record.id].name == "4b · site 2"
