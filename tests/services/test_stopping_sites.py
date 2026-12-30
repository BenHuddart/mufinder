"""Behaviour tests for the durable stopping-site records in :mod:`mufinder.services.stopping_sites`."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mufinder.services import energy_barrier_names

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    CalculationDefinition,
    Job,
    MuonSite,
)
from mufinder.services.muon_sites_summary import (
    store_muon_sites_summary_snapshot,
    unpin_muon_sites,
)
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_PAGE_OWNER,
)
from mufinder.services.project_survey import SurveyMarkerKind
from mufinder.services.site_generation_service import (
    UEP_COORDINATE_WARNING,
    generate_candidate_sites,
)
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    eligible_quantum_source_candidates,
    phonon_source_candidate_by_key,
    quantum_source_candidate_by_key,
)
from mufinder.services.stopping_sites import (
    DELETED_ANALYSIS_TEXT,
    MAGNETIC_FIELDS_ROUTE,
    NEEDS_RELAXED_STRUCTURE_REASON,
    NOT_ELIGIBLE_REASON,
    ON_PAGE_REASON,
    NOT_GROUPED_ANALYSIS,
    NOT_GROUPED_TEXT,
    SITE_CATALOGUE_COLUMNS,
    SITE_CATALOGUE_STATE_KEY,
    STALE_ANALYSIS_DELETED_REASON,
    STALE_GROUPING_CLEARED_REASON,
    STALE_REGROUPED_REASON,
    STALE_RELAXATION_REASON,
    STALE_REPRESENTATIVE_REASON,
    STALE_UEP_REGROUPED_REASON,
    STALE_UEP_SEARCH_REMOVED_REASON,
    STALE_UEP_SITE_REMOVED_REASON,
    SiteBrowserRow,
    SiteCatalogueFilter,
    SiteSelectionRequest,
    SiteUseKind,
    chosen_source_keys,
    default_cluster_site_name,
    default_uep_site_name,
    pinned_stopping_sites,
    preselected_sites,
    reconcile_after_relaxation_change,
    reconcile_stopping_sites,
    relaxed_site_rows,
    relaxed_site_selection_reason,
    rename_stopping_site,
    set_site_notes,
    site_browser_rows,
    site_catalogue_choices,
    site_catalogue_count_text,
    site_catalogue_filter,
    site_catalogue_sort_key,
    site_catalogue_survey_layer,
    site_record_names,
    site_selection_reason,
    observed_relaxation_settings,
    relaxation_input_files_found,
    site_relaxed_with_text,
    site_usage,
    site_use_link_text,
    stopping_site_by_key,
    stopping_sites,
    store_site_catalogue_filter,
)
from mufinder.services.uep_results import (
    forget_uep_source_jobs,
    store_uep_batch_search,
    uep_batch_search,
    uep_cluster_source_rows,
)
from tests.support.muon_sites import (
    host_project,
    ClusterSpec,
    add_relaxed_muon_site,
    bind_muon_relaxation_row,
    clustered_workspace,
    relaxation_job_id,
    remove_relaxation_jobs,
    store_workspaces,
    two_site_project,
)
from tests.support.structures import host_structure
from tests.support.uep_results import store_grouped_uep_search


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


def _chosen(key: str, label: str) -> dict[str, object]:
    """A relaxed-site page's parameters with ``key``'s site chosen for it (``Add sites…``)."""

    return {
        "configuration": {
            "sources": [{"key": key, "label": label}],
            "selected_sources": [key],
        }
    }


def _use_in_hyperfine(doc, key: str) -> CalculationDefinition:
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters=_chosen(key, "Row A"),
    )
    doc.calculations[definition.id] = definition
    return definition


def _regroup(doc, workspace, clusters) -> None:
    regrouped = clustered_workspace(doc.structures[doc.project.host_structure_id], clusters)
    workspace["clustering"] = regrouped["clustering"]
    store_workspaces(doc, workspace)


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


# --- browsing ----------------------------------------------------------------------


def _rows_by_name(doc):
    return {row.name: row for row in site_browser_rows(doc)}


def _four_member_project(doc, host):
    """A pinned analysis: cluster 1 of four relaxations (``a1`` represents it), cluster 2 of ``b``.

    Every relaxation has its Muon Relaxations row; a Hyperfine Coupling row uses cluster 1's site.
    """

    members = [
        add_relaxed_muon_site(doc, label=f"a{index}", total_energy=-100.0 + 0.001 * index)
        for index in range(1, 5)
    ]
    other = add_relaxed_muon_site(doc, label="b", total_energy=-99.5)
    for site in (*members, other):
        bind_muon_relaxation_row(
            doc, site, doc.jobs[relaxation_job_id(doc, site)], POSITIVE_MUON_CHARGE_STATE
        )
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(1, relaxation_job_id(doc, members[0]), (0.25, 0.25, 0.25), 0.0, "8i"),
            ClusterSpec(2, relaxation_job_id(doc, other), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
    )
    workspace["job_ids"] = [str(relaxation_job_id(doc, site)) for site in (*members, other)]
    result = workspace["clustering"]["result"]
    result["cluster_labels"] = [1, 1, 1, 1, 2]
    for cluster in result["clusters"]:
        first = cluster["cluster_index"] == 1
        cluster["representative_index"] = 0 if first else 4
        cluster["size"] = 4 if first else 1
    store_workspaces(doc, workspace)
    _pin(doc, workspace)
    record = next(r for r in _clusters(doc) if r.cluster_index == 1)
    _use_in_hyperfine(doc, record.source_key)
    assert _rows_by_name(doc)["8i · site 1"].member_count == 4
    return members, other, record


def _row(name, *, charge=POSITIVE_MUON_CHARGE_STATE, wyckoff="", analysis="a", pinned=False):
    return SiteBrowserRow(
        site_id=uuid4(),
        name=name,
        charge_state=charge,
        charge_label=charge,
        wyckoff_label=wyckoff,
        relative_energy_ev=None,
        member_count=1,
        analysis_key=analysis,
        analysis_name="Wide analysis" if analysis == "a" else NOT_GROUPED_TEXT,
        pinned=pinned,
        stale_reason="",
        fractional_position=(0.0, 0.0, 0.0),
        representative_job_id=None,
        facts=(),
        uses=(),
        notes="",
    )


# --- choosing sites for a relaxed-site page --------------------------------------------


def _request(doc, *, on_page=(), many: bool = True) -> SiteSelectionRequest:
    return SiteSelectionRequest(
        prompt="Select sites for hyperfine coupling",
        reason=relaxed_site_selection_reason(doc),
        on_page=frozenset(on_page),
        many=many,
    )


class TestStoppingSitesReconciliationAndBrowserRows:
    def test_default_names_read_the_wyckoff_label_and_the_rank(self) -> None:
        assert default_cluster_site_name("8c", 1) == "8c · site 1"
        assert default_cluster_site_name("", 3) == "Site 3"

    def test_each_cluster_and_each_ungrouped_relaxation_has_one_record(self, project) -> None:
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

    def test_regrouping_keeps_a_record_s_id_custom_name_and_notes(self, project) -> None:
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

    def test_a_record_follows_its_position_when_its_representative_leaves(self, project) -> None:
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

    def test_two_clusters_that_swap_order_keep_their_records(self, project) -> None:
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

    def test_a_reset_representative_leaves_its_record_stale_and_pinned(self, project) -> None:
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

    def test_only_muon_relaxation_changes_reconcile(self, project) -> None:
        _service, doc, host = project
        two_site_project(doc, host)
        doc.stopping_sites.clear()

        reconcile_after_relaxation_change(
            doc, [Job(workflow_stage=WorkflowStage.HYPERFINE_COUPLING)]
        )
        assert doc.stopping_sites == {}

        reconcile_after_relaxation_change(doc, [Job(workflow_stage=WorkflowStage.MUON_RELAXATION)])
        assert len(doc.stopping_sites) == 3

    def test_a_record_dropped_by_regrouping_stays_stale_while_a_row_uses_it(self, project) -> None:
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

    def test_an_unused_record_dropped_by_regrouping_is_removed(self, project) -> None:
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

    def test_a_single_relaxation_leaves_and_returns_with_its_workspace(self, project) -> None:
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

    def test_pinning_marks_the_analysis_s_records_and_unpinning_clears_them(self, project) -> None:
        _service, doc, host = project
        _low_a, _low_b, _high, workspace = two_site_project(doc, host)

        _pin(doc, workspace)
        assert [record.pinned for record in _clusters(doc)] == [True, True]
        assert not _singles(doc)[0].pinned

        unpin_muon_sites(doc, POSITIVE_MUON_CHARGE_STATE)
        assert [record.pinned for record in stopping_sites(doc)] == [False, False, False]

    def test_two_analyses_of_the_same_relaxations_have_their_own_records(self, project) -> None:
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

    def test_another_host_s_records_are_hidden_but_kept(self, project) -> None:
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

    def test_a_pin_on_a_missing_or_ungrouped_analysis_is_dropped(self, project) -> None:
        _service, doc, host = project
        _low_a, _low_b, _high, workspace = two_site_project(doc, host)
        _pin(doc, workspace)
        doc.project.muon_sites_summary["muonium"] = {"workspace_id": str(uuid4())}

        reconcile_stopping_sites(doc)

        assert list(doc.project.muon_sites_summary) == [POSITIVE_MUON_CHARGE_STATE]
        workspace["clustering"] = {}
        store_workspaces(doc, workspace)
        assert doc.project.muon_sites_summary == {}

    def test_a_key_a_record_leaves_behind_stays_while_a_row_uses_it(self, project) -> None:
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

    def test_cluster_members_come_from_the_grouped_labels(self, project) -> None:
        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)

        store_workspaces(doc, workspace)

        first, second = _clusters(doc)
        assert first.member_job_ids == [
            relaxation_job_id(doc, low_a),
            relaxation_job_id(doc, low_b),
        ]
        assert second.member_job_ids == [relaxation_job_id(doc, high)]

    def test_cluster_members_fall_back_to_the_representative_when_the_order_moved(
        self, project
    ) -> None:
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

    def test_a_zero_tolerance_matches_only_the_same_position(self, project) -> None:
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

    def test_a_relaxation_added_after_grouping_keeps_its_own_record(self, project) -> None:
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

    def test_a_current_record_wins_a_match_over_a_kept_stale_one(self, project) -> None:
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

    def test_clearing_a_custom_name_restores_the_default_on_a_kept_stale_record(
        self, project
    ) -> None:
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

    def test_browser_rows_list_every_site_in_catalogue_order_with_their_facts(
        self, project
    ) -> None:
        _service, doc, host = project
        low_a, _low_b, _high, workspace = two_site_project(doc, host)
        low_a.generation_method = "random"
        _pin(doc, workspace)
        workspace_id = workspace["id"]

        rows = site_browser_rows(doc)

        assert [row.name for row in rows] == ["8c · site 1", "4b · site 2", "low_b"]
        first, second, single = rows
        assert [row.analysis_key for row in rows] == [
            workspace_id,
            workspace_id,
            NOT_GROUPED_ANALYSIS,
        ]
        assert [row.analysis_name for row in rows] == ["Analysis", "Analysis", NOT_GROUPED_TEXT]
        assert [row.pinned for row in rows] == [True, True, False]
        assert [row.charge_label for row in rows] == ["Positive muon"] * 3
        assert [row.member_count for row in rows] == [1, 1, 1]
        assert first.relative_energy_ev == 0.0 and second.relative_energy_ev == 0.5
        assert first.facts[0] == (
            ("Origin", "Analysis, cluster 1"),
            ("Grouped by", "Connected components"),
        )
        assert first.facts[1] == (("Found by", "random (1)"), ("Representative", "relax-low_a"))
        assert first.facts[2] == (("Position", "0.2500, 0.2500, 0.2500"), ("Wyckoff", "8c"))
        assert single.facts[0] == (("Origin", "Single relaxation"),)
        assert single.wyckoff_label == ""
        assert first.uses == ()

    def test_members_is_the_size_the_grouping_recorded_for_the_cluster(self, project) -> None:
        _service, doc, host = project
        _low_a, _low_b, _high, workspace = two_site_project(doc, host)
        # A grouping of five whose stored labels no longer match today's relaxations:
        # the record keeps its representative alone, the count stays the cluster's.
        workspace["clustering"]["result"]["clusters"][1]["size"] = 5
        store_workspaces(doc, workspace)
        record = next(r for r in stopping_sites(doc) if r.name == "8c · site 1")
        assert len(record.member_job_ids) == 1

        rows = _rows_by_name(doc)
        assert rows["8c · site 1"].member_count == 5
        assert rows["4b · site 2"].member_count == 1
        assert rows["low_b"].member_count == 1

        # With its cluster gone from the grouping, the record's members count.
        workspace["clustering"]["result"]["clusters"][1]["cluster_index"] = 9
        doc.analysis_workspaces[record.workspace_id].clustering = workspace["clustering"]
        assert _rows_by_name(doc)["8c · site 1"].member_count == len(record.member_job_ids)

    def test_a_stale_record_does_not_take_the_size_of_a_cluster_that_reuses_its_index(
        self,
        project,
    ) -> None:
        _service, doc, host = project
        low_a, low_b, high, workspace = two_site_project(doc, host)
        workspace["job_ids"] = sorted(
            str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
        )
        store_workspaces(doc, workspace)
        high_record = next(
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
        )
        assert high_record.cluster_index == 2
        _use_in_hyperfine(doc, high_record.source_key)

        # Regrouped: index 2 now names another cluster, of seven, at another place.
        _regroup(
            doc,
            workspace,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a)),
                ClusterSpec(2, relaxation_job_id(doc, low_b), (0.1, 0.2, 0.3), 0.2),
            ],
        )
        workspace["clustering"]["result"]["clusters"][1]["size"] = 7
        doc.analysis_workspaces[high_record.workspace_id].clustering = workspace["clustering"]
        kept = doc.stopping_sites[high_record.id]
        assert kept.stale_reason == STALE_REGROUPED_REASON

        (row,) = [row for row in site_browser_rows(doc) if row.site_id == kept.id]

        # A stale site's cluster is gone: it counts no members (the catalogue shows a dash).
        assert row.member_count is None

    def test_browser_rows_name_a_deleted_analysis_and_the_stale_reason(self, project) -> None:
        _service, doc, host = project
        _low_a, _low_b, high, _workspace = two_site_project(doc, host)
        high.generation_method = "random"
        high_record = next(
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
        )
        _use_in_hyperfine(doc, high_record.source_key)
        job = doc.jobs[relaxation_job_id(doc, high)]
        job.status = JobStatus.DEFINED
        reconcile_after_relaxation_change(doc, [job])

        store_workspaces(doc)

        row = next(row for row in site_browser_rows(doc) if row.site_id == high_record.id)
        assert row.analysis_name == DELETED_ANALYSIS_TEXT
        assert row.stale_reason == STALE_ANALYSIS_DELETED_REASON
        # The reset representative still names the site it relaxed.
        assert row.facts[1][0] == ("Found by", "random (1)")

    def test_removing_member_jobs_leaves_the_catalogue_agreeing_with_the_cleared_grouping(
        self,
        project,
    ) -> None:
        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        next(c for c in workspace["clustering"]["result"]["clusters"] if c["cluster_index"] == 1)[
            "size"
        ] = 2
        store_workspaces(doc, workspace)
        _pin(doc, workspace)
        high_record = next(
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
        )
        _use_in_hyperfine(doc, high_record.source_key)
        before = _rows_by_name(doc)
        assert (before["8c · site 1"].member_count, before["8c · site 1"].pinned) == (2, True)
        low_b_job, high_job = relaxation_job_id(doc, low_b), relaxation_job_id(doc, high)
        remove_relaxation_jobs(doc, low_b, high)

        rows = site_browser_rows(doc)
        assert not any(row.pinned for row in rows)
        live = [row for row in rows if not row.stale_reason]
        # The relaxation left is its own site now; no live row counts a removed relaxation.
        assert [(row.analysis_key, row.member_count) for row in live] == [(NOT_GROUPED_ANALYSIS, 1)]
        assert live[0].representative_job_id == relaxation_job_id(doc, low_a)
        # The removed representative's record stays, stale, for the Hyperfine row that uses it;
        # its relaxation is gone, and it counts no members. What it stores is unchanged.
        (stale,) = [row for row in rows if row.stale_reason]
        assert stale.site_id == high_record.id
        assert stale.stale_reason == STALE_RELAXATION_REASON
        assert stale.member_count is None
        assert doc.stopping_sites[stale.site_id].member_job_ids == [high_job]
        assert not any(low_b_job in record.member_job_ids for record in doc.stopping_sites.values())

    @pytest.mark.parametrize("steps", ["together", "one-by-one"])
    def test_a_removed_representative_reads_the_same_however_it_was_removed(
        self, project, steps: str
    ) -> None:
        _service, doc, host = project
        members, other, record = _four_member_project(doc, host)
        survivors = {relaxation_job_id(doc, site) for site in members[1:]}

        if steps == "together":
            remove_relaxation_jobs(doc, members[0], other)
        else:
            remove_relaxation_jobs(doc, other)
            remove_relaxation_jobs(doc, members[0])

        rows = site_browser_rows(doc)
        (stale,) = [row for row in rows if row.stale_reason]
        assert stale.stale_reason == STALE_RELAXATION_REASON
        assert stale.member_count is None
        assert doc.stopping_sites[stale.site_id].source_key == record.source_key
        live = [row for row in rows if not row.stale_reason]
        assert {row.representative_job_id for row in live} == survivors
        assert [row.member_count for row in live] == [1, 1, 1]
        assert not any(row.pinned for row in rows)

    def test_a_stale_site_whose_relaxation_remains_reads_grouping_cleared(self, project) -> None:
        from mufinder.services.analysis_workspaces import remove_relaxations_from_workspace

        _service, doc, host = project
        members, other, record = _four_member_project(doc, host)
        # A row that still uses a key the record kept from an earlier representative.
        doc.stopping_sites[record.id].source_key = "earlier-key"
        _use_in_hyperfine(doc, "earlier-key")

        remove_relaxations_from_workspace(
            doc, str(record.workspace_id), [relaxation_job_id(doc, other)]
        )

        # The record follows its relaxation out of the grouping; the row's old key keeps
        # a stale record of its own.
        assert doc.stopping_sites[record.id].representative_job_id == relaxation_job_id(
            doc, members[0]
        )
        assert doc.stopping_sites[record.id].stale_reason == ""
        (kept,) = [r for r in doc.stopping_sites.values() if r.source_key == "earlier-key"]
        assert relaxation_job_id(doc, members[0]) in doc.jobs
        assert kept.stale_reason == STALE_GROUPING_CLEARED_REASON
        (row,) = [row for row in site_browser_rows(doc) if row.site_id == kept.id]
        assert row.member_count is None
        assert row.stale_reason == STALE_GROUPING_CLEARED_REASON

    def test_regrouping_without_a_removed_relaxation_keeps_relaxation_stale_reason(
        self, project
    ) -> None:
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        _pin(doc, workspace)
        high_record = next(
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
        )
        _use_in_hyperfine(doc, high_record.source_key)

        remove_relaxation_jobs(doc, high)
        assert doc.stopping_sites[high_record.id].stale_reason == STALE_RELAXATION_REASON

        # Regroup the cleared analysis with only the surviving relaxations.
        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(doc, updated, [ClusterSpec(1, relaxation_job_id(doc, low_a))])

        kept = doc.stopping_sites[high_record.id]
        assert kept.stale_reason == STALE_RELAXATION_REASON
        assert not kept.pinned
        (row,) = [row for row in site_browser_rows(doc) if row.site_id == high_record.id]
        assert row.stale_reason == STALE_RELAXATION_REASON
        assert reconcile_stopping_sites(doc) == set()
        assert row.member_count is None

    def test_regrouping_without_a_restarted_relaxation_keeps_relaxation_stale_reason(
        self, project
    ) -> None:
        from mufinder.services.analysis_workspaces import (
            find_analysis_workspace,
            release_removed_relaxations,
        )

        _service, doc, host = project
        low_a, _low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        _pin(doc, workspace)
        high_record = next(
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, high)
        )
        _use_in_hyperfine(doc, high_record.source_key)

        high_job = doc.jobs[relaxation_job_id(doc, high)]
        high_job.status = JobStatus.DEFINED
        release_removed_relaxations(doc, [high_job.id])
        assert doc.stopping_sites[high_record.id].stale_reason == STALE_RELAXATION_REASON

        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(doc, updated, [ClusterSpec(1, relaxation_job_id(doc, low_a))])

        kept = doc.stopping_sites[high_record.id]
        assert kept.stale_reason == STALE_RELAXATION_REASON
        assert not kept.pinned
        (row,) = [row for row in site_browser_rows(doc) if row.site_id == high_record.id]
        assert row.stale_reason == STALE_RELAXATION_REASON
        assert reconcile_stopping_sites(doc) == set()

    def test_browser_rows_link_each_use_to_its_page_and_row(self, project, monkeypatch) -> None:
        _service, doc, host = project
        low_a, _low_b, high, _workspace = two_site_project(doc, host)
        first = _rows_by_name(doc)["8c · site 1"]
        key = _key(doc, low_a)
        _use_in_hyperfine(doc, key)
        # A second definition listing the same row gives one link, not two.
        _use_in_hyperfine(doc, key)
        phonons = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="quantum_definition",
            parameters=_chosen(key, "Low site"),
        )
        doc.calculations[phonons.id] = phonons
        path_label = "8c · site 1 → 4b · site 2"
        doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {
            "generated_sources": [
                {
                    "key": "path-1",
                    "label": path_label,
                    "reactant_job_id": str(relaxation_job_id(doc, low_a)),
                    "product_job_id": str(relaxation_job_id(doc, high)),
                }
            ]
        }
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site

        row_1 = add_row_from_stopping_site(doc, first.site_id, label="Pinned field")
        row_2 = add_row_from_stopping_site(doc, first.site_id, label="Second field")

        # Each link names its row as the page does: a site as the Site column gives
        # it, a path as the Energy Barriers paths table gives it.
        page_path_name = "8c · site 1 → 4b · site 2 · positive muon"
        monkeypatch.setattr(
            energy_barrier_names,
            "energy_barrier_hop_names",
            lambda _doc: {"path-1": page_path_name},
        )
        candidate = quantum_source_candidate_by_key(doc, key)
        # Both pages name a site's row by its record, as the Site catalogue does.
        hyperfine_name = phonon_name = site_record_names(doc, [candidate])[key]
        assert hyperfine_name == "8c · site 1"
        path_label = page_path_name

        uses = _rows_by_name(doc)["8c · site 1"].uses

        assert [(use.kind, use.route, use.row_key, use.label) for use in uses] == [
            (SiteUseKind.HYPERFINE_COUPLING, "hyperfine_coupling", key, hyperfine_name),
            (SiteUseKind.QUANTUM_CORRECTIONS, "quantum_corrections", key, phonon_name),
            (SiteUseKind.ENERGY_BARRIERS, "energy_barriers", "path-1", path_label),
            (SiteUseKind.MAGNETIC_FIELDS, "magnetic_fields", str(row_1.id), "Pinned field"),
            (SiteUseKind.MAGNETIC_FIELDS, "magnetic_fields", str(row_2.id), "Second field"),
        ]
        assert [site_use_link_text(use) for use in uses] == [
            "Hyperfine Coupling: 8c · site 1 →",
            "Quantum Corrections: 8c · site 1 →",
            f"Energy Barriers: {path_label} →",
            "Magnetic Fields: Pinned field →",
            "Magnetic Fields: Second field →",
        ]
        assert _rows_by_name(doc)["4b · site 2"].uses[0].kind is SiteUseKind.ENERGY_BARRIERS
        assert MAGNETIC_FIELDS_ROUTE == MAGNETIC_FIELD_PAGE_OWNER

    def test_the_filter_matches_by_search_charge_analysis_and_pin(self) -> None:
        pinned = _row("8g · site 1", wyckoff="8g", pinned=True)
        muonium = _row("Mu site", charge=MUONIUM_CHARGE_STATE)
        single = _row("relax-7", analysis=NOT_GROUPED_ANALYSIS)
        rows = [pinned, muonium, single]

        def shown(site_filter, *, any_pinned=True):
            return [row.name for row in rows if site_filter.matches(row, any_pinned=any_pinned)]

        everything = SiteCatalogueFilter(pinned_only=False)
        assert shown(SiteCatalogueFilter()) == ["8g · site 1"]
        assert shown(SiteCatalogueFilter(), any_pinned=False) == [
            "8g · site 1",
            "Mu site",
            "relax-7",
        ]
        assert shown(replace(everything, search="8G")) == ["8g · site 1"]
        assert shown(replace(everything, search="wide")) == ["8g · site 1", "Mu site"]
        assert shown(replace(everything, search="not grouped")) == ["relax-7"]
        assert shown(replace(everything, charge_state=MUONIUM_CHARGE_STATE)) == ["Mu site"]
        assert shown(replace(everything, analysis=NOT_GROUPED_ANALYSIS)) == ["relax-7"]
        assert SiteCatalogueFilter(search="x", analysis="a").cleared() == everything

    def test_the_choices_sort_keys_and_count_line(self) -> None:
        rows = [
            _row("b", charge=MUONIUM_CHARGE_STATE),
            _row("A", analysis=NOT_GROUPED_ANALYSIS),
            _row("c", wyckoff="4a", pinned=True),
        ]

        charges, analyses = site_catalogue_choices(rows)

        assert charges == [
            (POSITIVE_MUON_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE),
            (MUONIUM_CHARGE_STATE, MUONIUM_CHARGE_STATE),
        ]
        assert analyses == [("a", "Wide analysis"), (NOT_GROUPED_ANALYSIS, NOT_GROUPED_TEXT)]

        def order(column):
            return [r.name for r in sorted(rows, key=lambda r: site_catalogue_sort_key(r, column))]

        assert order(0) == ["A", "b", "c"]
        assert order(1) == ["A", "c", "b"]
        assert order(2) == ["c", "b", "A"]
        assert order(5) == ["b", "c", "A"]
        assert order(len(SITE_CATALOGUE_COLUMNS) - 1)[0] == "c"
        # A stale site counts no members: by Members the stale sites sort together, after every count.
        sized = [
            replace(_row("stale one"), member_count=None),
            replace(_row("four"), member_count=4),
            replace(_row("stale two"), member_count=None),
            replace(_row("two"), member_count=2),
        ]
        by_members = sorted(
            sized, key=lambda r: site_catalogue_sort_key(r, SITE_CATALOGUE_COLUMNS.index("Members"))
        )
        assert [r.name for r in by_members] == ["two", "four", "stale one", "stale two"]
        assert site_catalogue_count_text(3, 11) == "3 of 11 sites shown"
        assert site_catalogue_count_text(1, 1) == "1 of 1 site shown"

    def test_the_filter_is_stored_once_and_read_back_against_what_is_listed(self, project) -> None:
        _service, doc, host = project
        _low_a, _low_b, _high, workspace = two_site_project(doc, host)
        rows = site_browser_rows(doc)

        assert site_catalogue_filter(doc, rows) == SiteCatalogueFilter()

        stored = SiteCatalogueFilter("site", POSITIVE_MUON_CHARGE_STATE, workspace["id"], False)
        assert store_site_catalogue_filter(doc, stored)
        assert not store_site_catalogue_filter(doc, stored)
        assert doc.ui_state[SITE_CATALOGUE_STATE_KEY]["analysis"] == workspace["id"]
        assert site_catalogue_filter(doc, rows) == stored

        # A value nothing listed has any more falls back to every value.
        doc.ui_state[SITE_CATALOGUE_STATE_KEY].update(
            charge_state=MUONIUM_CHARGE_STATE, analysis="gone", pinned_only="yes"
        )
        assert site_catalogue_filter(doc, rows) == SiteCatalogueFilter("site", "", "", True)

    def test_the_survey_layer_has_one_marker_per_shown_site(self, project) -> None:
        _service, doc, host = project
        two_site_project(doc, host)
        rows = site_browser_rows(doc)

        layer = site_catalogue_survey_layer(rows)

        assert layer is not None and layer.title == ""
        assert [marker.detail for marker in layer.markers] == [row.name for row in rows]
        assert layer.markers[0].position == (0.25, 0.25, 0.25)
        assert [marker.source for marker in layer.markers] == [
            ("stopping_site", str(row.site_id)) for row in rows
        ]
        assert site_catalogue_survey_layer([]) is None

    def test_relaxed_with_reads_the_row_s_cell_and_the_relaxation_s_files(
        self, project, tmp_path
    ) -> None:
        _service, doc, host = project
        workspace = _bound_project(doc, host)[3]
        store_workspaces(doc, workspace)
        first = site_browser_rows(doc)[0]
        job = doc.jobs[first.representative_job_id]
        folder = tmp_path / job.label
        folder.mkdir()
        (folder / f"{job.label}.param").write_text(
            "xc_functional : PBE\ncut_off_energy : 700 ev\n", encoding="utf-8"
        )
        (folder / f"{job.label}.cell").write_text(
            "%BLOCK LATTICE_CART\n5 0 0\n0 5 0\n0 0 5\n%ENDBLOCK LATTICE_CART\n"
            "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
            "KPOINT_MP_GRID : 4 4 4\n",
            encoding="utf-8",
        )

        def own_folder(candidate):
            return folder if candidate.id == job.id else None

        text = site_relaxed_with_text(doc, first, own_folder)

        assert text == "Unit cell · PBE · 700 eV · 4×4×4 k-points"
        assert site_relaxed_with_text(doc, first, lambda _job: None) == "Unit cell"
        assert site_relaxed_with_text(None, first, own_folder) == "—"

        # A newer job that wrote the same seed in that folder owns the files now.
        newer = replace(job, id=uuid4(), created_at=job.created_at + timedelta(hours=1))
        doc.jobs[newer.id] = newer

        def shared_folder(candidate):
            return folder if candidate.id in {job.id, newer.id} else None

        assert site_relaxed_with_text(doc, first, shared_folder) == "Unit cell"

    def test_observed_relaxation_settings_read_the_job_s_own_files(self, project, tmp_path) -> None:
        _service, doc, host = project
        workspace = _bound_project(doc, host)[3]
        store_workspaces(doc, workspace)
        job = doc.jobs[site_browser_rows(doc)[0].representative_job_id]
        folder = tmp_path / job.label
        folder.mkdir()
        (folder / f"{job.label}.param").write_text(
            "cut_off_energy : 700 eV\nbasis_precision : FINE\n", encoding="utf-8"
        )
        (folder / f"{job.label}.cell").write_text(
            "%BLOCK LATTICE_CART\n5 0 0\n0 5 0\n0 0 5\n%ENDBLOCK LATTICE_CART\n"
            "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
            "KPOINT_MP_GRID : 4 4 4\n",
            encoding="utf-8",
        )

        settings = observed_relaxation_settings(
            doc, job, lambda candidate: folder if candidate.id == job.id else None
        )

        assert settings is not None
        assert settings["cut_off_energy"] == (700.0, "ev")
        assert settings["kpoint_mp_grid"] == (4, 4, 4)
        assert str(settings["basis_precision"]).casefold() == "fine"
        assert observed_relaxation_settings(doc, job, lambda _job: None) is None
        own = lambda candidate: folder if candidate.id == job.id else None  # noqa: E731
        assert relaxation_input_files_found(doc, job, own) == (True, True)
        (folder / f"{job.label}.param").unlink()
        assert relaxation_input_files_found(doc, job, own) == (False, True)
        assert relaxation_input_files_found(doc, job, lambda _job: None) == (False, False)
        (folder / f"{job.label}.param").write_text("cut_off_energy : 700 eV\n", encoding="utf-8")
        # A newer job that wrote the same seed in that folder owns the files now.
        newer = replace(job, id=uuid4(), created_at=job.created_at + timedelta(hours=1))
        doc.jobs[newer.id] = newer
        shared = lambda candidate: folder if candidate.id in {job.id, newer.id} else None  # noqa: E731
        assert observed_relaxation_settings(doc, job, shared) is None
        assert relaxation_input_files_found(doc, job, shared) == (False, False)

    @pytest.mark.parametrize(
        ("saved_name", "shown"),
        [("2x2x2 supercell", "2x2x2 supercell"), (None, "Supercell 2x2x2")],
        ids=["saved name starting with a digit", "unsaved matrix"],
    )
    def test_relaxed_with_names_a_saved_supercell_by_its_own_name(
        self, project, monkeypatch, saved_name, shown
    ) -> None:
        from mufinder.services import supercell_assets

        _service, doc, host = project
        workspace = _bound_project(doc, host)[3]
        store_workspaces(doc, workspace)
        first = site_browser_rows(doc)[0]

        def label(document, *, host_structure_id, matrix):  # noqa: ANN001, ANN202
            return saved_name if document is not None and saved_name else "2x2x2"

        monkeypatch.setattr(supercell_assets, "supercell_display_label", label)

        assert site_relaxed_with_text(doc, first, lambda _job: None) == shown

    def test_the_accept_label_counts_the_chosen_sites(self) -> None:
        request = SiteSelectionRequest(prompt="Choose", reason=lambda _record: "")

        assert [request.accept_label(count) for count in (0, 1, 2)] == [
            "Add sites",
            "Add 1 site",
            "Add 2 sites",
        ]
        assert replace(request, many=False).accept_label(0) == "Add site"

    def test_the_pinned_sites_a_page_can_use_start_chosen(self, project) -> None:
        _service, doc, host = project
        low_a, low_b, high, workspace = two_site_project(doc, host)
        _pin(doc, workspace)
        reconcile_stopping_sites(doc)
        rows = site_browser_rows(doc)
        by_name = {row.name: row for row in rows}

        assert chosen_source_keys(doc, preselected_sites(doc, rows, _request(doc))) == [
            str(low_a.id),
            str(high.id),
        ]
        # A site the page lists already is not offered again, and says why.
        on_page = _request(doc, on_page={str(low_a.id)})
        assert chosen_source_keys(doc, preselected_sites(doc, rows, on_page)) == [str(high.id)]
        assert site_selection_reason(doc, by_name["8c · site 1"], on_page) == ON_PAGE_REASON
        # low_b is not pinned, but the page can use it.
        assert site_selection_reason(doc, by_name["low_b"], on_page) == ""
        # Choosing one site starts with none.
        assert preselected_sites(doc, rows, _request(doc, many=False)) == []

    def test_a_site_with_no_completed_relaxation_cannot_be_chosen(self, project) -> None:
        _service, doc, host = project
        low_a, _low_b, _high, _workspace = two_site_project(doc, host)
        reconcile_stopping_sites(doc)
        doc.jobs[relaxation_job_id(doc, low_a)].status = JobStatus.DEFINED
        (row,) = [row for row in site_browser_rows(doc) if row.name == "8c · site 1"]

        assert site_selection_reason(doc, row, _request(doc)) == NOT_ELIGIBLE_REASON

    def test_a_page_lists_its_chosen_sites_and_a_stale_one_last(self, project) -> None:
        _service, doc, host = project
        low_a, low_b, high, workspace = two_site_project(doc, host)
        reconcile_stopping_sites(doc)
        definition = _use_in_hyperfine(doc, str(high.id))
        definition.parameters["configuration"]["selected_sources"] = [
            str(high.id),
            str(low_a.id),
        ]

        rows = relaxed_site_rows(doc, definition)
        assert [(row.name, row.stale_reason) for row in rows] == [
            ("8c · site 1", ""),
            ("4b · site 2", ""),
        ]
        assert not any(row.has_job for row in rows)

        # low_a's relaxation is reset: its row stays, last and greyed, with the reason.
        doc.jobs[relaxation_job_id(doc, low_a)].status = JobStatus.DEFINED
        rows = relaxed_site_rows(doc, definition)
        assert [(row.name, row.candidate is None, bool(row.stale_reason)) for row in rows] == [
            ("4b · site 2", False, False),
            ("8c · site 1", True, True),
        ]
        assert low_b  # not chosen, so never listed

    def test_a_site_stored_on_a_page_but_never_chosen_or_run_is_not_a_use(self, project) -> None:
        _service, doc, host = project
        low_a, _low_b, _high, _workspace = two_site_project(doc, host)
        key = str(low_a.id)
        definition = _use_in_hyperfine(doc, key)
        definition.parameters["configuration"].pop("selected_sources")

        assert _rows_by_name(doc)["8c · site 1"].uses == ()

    def test_site_usage_points_to_result_row_key_for_orphaned_quantum_result(self, project) -> None:
        from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Result
        from mufinder.services.stopping_sites import SiteUseKind, site_usage, stopping_sites_by_key
        from mufinder.services.zpe_ranking import PHONON_JOB_MAPPING
        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

        _service, doc, host = project
        low_a, _low_b, _high, _workspace = two_site_project(doc, host)
        key = str(low_a.id)
        phonon_job = Job(
            label="quantum_phonon_low_a",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        doc.jobs[phonon_job.id] = phonon_job
        run = CalculationRun(job_id=phonon_job.id, status=JobStatus.COMPLETED)
        result = Result(
            calculation_run_id=run.id,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"muon_zpe_total_eV": 0.5},
        )
        run.result_id = result.id
        doc.runs[run.id] = run
        doc.results[result.id] = result
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={
                PHONON_JOB_MAPPING: {key: str(phonon_job.id)},
                "configuration": {
                    "sources": [{"key": key, "label": "low_a"}],
                    "selected_sources": [key],
                },
            },
        )
        doc.calculations[definition.id] = definition
        reconcile_stopping_sites(doc)

        # While eligible, Used in points directly to the site key.
        record = stopping_sites_by_key(doc)[key]
        (use,) = site_usage(doc, record)
        assert use.kind is SiteUseKind.QUANTUM_CORRECTIONS
        assert use.row_key == key

        # Once the source relaxation is cleared, Used in points to the read-only ``result:<id>`` row.
        low_a.clear_relaxation()
        reconcile_stopping_sites(doc)
        record = stopping_sites_by_key(doc)[key]
        (orphan_use,) = site_usage(doc, record)
        assert orphan_use.kind is SiteUseKind.QUANTUM_CORRECTIONS
        assert orphan_use.row_key == f"result:{result.id}"


# --- UEP sites ---------------------------------------------------------------


def _uep_records_of(doc):
    return [
        record for record in stopping_sites(doc) if record.origin_kind == STOPPING_SITE_UEP_ORIGIN
    ]


class TestStoppingSitesUepAndPreservedAnnotations:
    def test_uep_batch_search_sites_reconcile_with_wyckoff_energy_and_facts(self, project) -> None:
        _service, doc, host = project
        job = store_grouped_uep_search(doc, host, label="FeO UEP")

        records = _uep_records_of(doc)
        assert len(records) == 2
        first, second = records
        assert first.origin_kind == STOPPING_SITE_UEP_ORIGIN
        assert first.charge_state == ""
        assert not first.pinned and not second.pinned
        assert first.representative_job_id == job.id
        assert first.source_key == f"uep:{job.id}:0"
        assert second.source_key == f"uep:{job.id}:4"
        assert first.wyckoff_label and first.multiplicity is not None
        assert first.name == default_uep_site_name(first.wyckoff_label, 1)
        assert first.relative_energy_ev == pytest.approx(0.0)
        assert second.relative_energy_ev == pytest.approx(0.4)
        # Idempotent on repeated reconcile.
        assert reconcile_stopping_sites(doc) == set()

        rows = site_browser_rows(doc)
        assert [row.charge_label for row in rows] == ["—", "—"]
        assert [row.analysis_name for row in rows] == ["UEP (FeO UEP)", "UEP (FeO UEP)"]
        assert [row.member_count for row in rows] == [4, 2]
        assert [row.pinned for row in rows] == [False, False]
        facts = dict(item for group in rows[0].facts for item in group)
        assert facts["UEP source job"] == "FeO UEP"
        assert facts["Position"] == "0.2500, 0.2500, 0.2500"
        assert "Å" in facts["Nearest atoms"]
        assert site_relaxed_with_text(doc, rows[0], lambda _job: None) == "—"

        charges, analyses = site_catalogue_choices(rows)
        assert charges == []
        assert analyses == [(f"uep:{job.id}", "UEP (FeO UEP)")]

        layer = site_catalogue_survey_layer(rows)
        assert layer is not None
        assert [marker.kind for marker in layer.markers] == [
            SurveyMarkerKind.UEP_MINIMUM,
            SurveyMarkerKind.UEP_MINIMUM,
        ]

    def test_uep_custom_name_and_notes_survive_regrouping_and_renumbering(self, project) -> None:
        _service, doc, host = project
        job = store_grouped_uep_search(
            doc,
            host,
            minima=[((0.25, 0.25, 0.25), -16.0, 3), ((0.5, 0.0, 0.0), -15.5, 2)],
        )
        first, second = _uep_records_of(doc)
        assert rename_stopping_site(doc, first.id, "Tetrahedral UEP")
        assert set_site_notes(doc, first.id, "Lowest electrostatic minimum")
        assert rename_stopping_site(doc, second.id, "Face UEP")

        # Regrouping swaps cluster ranks and shifts the first minimum slightly within tolerance.
        store_grouped_uep_search(
            doc,
            host,
            job=job,
            minima=[((0.5, 0.0, 0.0), -16.2, 5), ((0.26, 0.25, 0.25), -15.8, 4)],
            tolerance_ang=0.25,
        )

        by_id = {record.id: record for record in _uep_records_of(doc)}
        assert set(by_id) == {first.id, second.id}
        assert by_id[first.id].name == "Tetrahedral UEP"
        assert by_id[first.id].notes == "Lowest electrostatic minimum"
        assert by_id[first.id].rank == 2
        assert by_id[second.id].name == "Face UEP"
        assert by_id[second.id].rank == 1

        # Clearing the custom name restores the default UEP name.
        assert rename_stopping_site(doc, first.id, "")
        assert doc.stopping_sites[first.id].name == default_uep_site_name(
            doc.stopping_sites[first.id].wyckoff_label, 2
        )

    def test_orphaned_generated_uep_sites_reconcile_without_duplicating_live_search(
        self, project
    ) -> None:
        service, doc, host = project
        job = store_grouped_uep_search(
            doc, host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 3)]
        )
        (live_record,) = _uep_records_of(doc)
        assert rename_stopping_site(doc, live_record.id, "Centre minimum")
        assert set_site_notes(doc, live_record.id, "Keep across orphan transition")

        # A generated UEP site at the same position as the live search is not duplicated.
        matching_site = MuonSite(
            label="UEP cluster 1",
            generation_method="uep_cluster",
            source_structure_id=host.id,
            initial_fractional_position=[0.25, 0.25, 0.25],
            initial_cartesian_position=[1.0, 1.0, 1.0],
            properties={
                "source_job_id": str(job.id),
                "source_job_label": "FeO UEP",
                "cluster_index": 1,
                "uep_position_frame": "host",
            },
        )
        shifted_site = MuonSite(
            label="UEP site 2",
            generation_method="uep_cluster",
            source_structure_id=host.id,
            initial_fractional_position=[0.1, 0.2, 0.3],
            initial_cartesian_position=[0.4, 0.8, 1.2],
            properties={
                "source_job_id": str(job.id),
                "source_job_label": "FeO UEP",
                "cluster_index": 2,
                "uep_position_frame": "host",
            },
        )
        doc.sites[matching_site.id] = matching_site
        doc.sites[shifted_site.id] = shifted_site
        reconcile_stopping_sites(doc)

        assert len(_uep_records_of(doc)) == 2
        assert {record.source_key for record in _uep_records_of(doc)} == {
            f"uep:{job.id}:0",
            f"uep_site:{shifted_site.id}",
        }

        # Removing the live UEP search promotes the matching generated site and preserves its custom name & notes.
        forget_uep_source_jobs(doc, {job.id})
        records = _uep_records_of(doc)
        assert len(records) == 2
        promoted = next(
            record for record in records if record.representative_site_id == matching_site.id
        )
        assert promoted.id == live_record.id
        assert promoted.name == "Centre minimum"
        assert promoted.notes == "Keep across orphan transition"

        # Removing the orphaned generated site prunes its record.
        service.remove_candidate_sites(doc, [matching_site.id, shifted_site.id])
        assert _uep_records_of(doc) == []

    def test_generated_asymmetric_unit_representative_deduplicates_against_raw_uep_minimum(
        self,
        project,
    ) -> None:
        _service, doc, host = project
        # Raw optimisation sits at (0.75, 0.75, 0.75); in this centrosymmetric cubic cell
        # group_uep_minima folds the group's asymmetric-unit representative to (0.25, 0.25, 0.25).
        job = store_grouped_uep_search(
            doc, host, label="FeO UEP", minima=[((0.75, 0.75, 0.75), -16.0, 2)]
        )
        rows = uep_cluster_source_rows(doc, {job.id})
        assert len(rows) == 1
        outcome = generate_candidate_sites(
            doc, method="uep_clusters", parameters={"selections": rows}
        )
        (generated,) = outcome.sites
        assert generated.initial_fractional_position == pytest.approx([0.25, 0.25, 0.25])

        reconcile_stopping_sites(doc)
        # The generated asymmetric-unit representative deduplicates against the live UEP group.
        assert len(_uep_records_of(doc)) == 1

        # A genuinely shifted generated start still appears as its own catalogue row.
        shifted = MuonSite(
            label="Shifted UEP",
            generation_method="uep_cluster",
            source_structure_id=host.id,
            initial_fractional_position=[0.1, 0.2, 0.3],
            initial_cartesian_position=[0.4, 0.8, 1.2],
            properties={"source_job_id": str(job.id), "uep_position_frame": "host"},
        )
        doc.sites[shifted.id] = shifted
        reconcile_stopping_sites(doc)
        assert len(_uep_records_of(doc)) == 2

    def test_uep_stale_record_kept_only_while_referenced_downstream(self, project) -> None:
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site, remove_rows

        _service, doc, host = project
        job = store_grouped_uep_search(
            doc,
            host,
            label="FeO UEP",
            minima=[((0.25, 0.25, 0.25), -16.0, 4), ((0.5, 0.0, 0.0), -15.6, 2)],
        )
        first, second = _uep_records_of(doc)
        mf_row = add_row_from_stopping_site(doc, first.id, label="UEP field")

        # Only the referenced UEP site reports Magnetic Fields usage.
        assert [use.kind for use in site_usage(doc, first)] == [SiteUseKind.MAGNETIC_FIELDS]
        assert site_usage(doc, second) == []

        # Regrouping without the first site (keeping the search's results list, as regrouping does)
        # keeps the referenced first site stale while the second stays live at its representative index.
        current = uep_batch_search(doc, job.id)
        assert current is not None
        regrouped_payload = current.payload()
        regrouped_payload["grouping"] = {
            **regrouped_payload["grouping"],
            "clusters": [
                {
                    **regrouped_payload["grouping"]["clusters"][1],
                    "cluster_index": 1,
                }
            ],
        }
        store_uep_batch_search(doc, job, regrouped_payload)
        assert first.id in doc.stopping_sites
        assert doc.stopping_sites[first.id].stale_reason == STALE_UEP_REGROUPED_REASON

        # Removing the entire UEP search keeps ONLY the referenced first site (now search-removed) and prunes the second.
        forget_uep_source_jobs(doc, {job.id})
        assert list(doc.stopping_sites) == [first.id]
        stale = doc.stopping_sites[first.id]
        assert stale.stale_reason == STALE_UEP_SEARCH_REMOVED_REASON
        (row,) = site_browser_rows(doc)
        assert row.member_count is None
        assert row.analysis_name == "UEP (FeO UEP)"

        # Clearing the downstream reference prunes the stale UEP site.
        remove_rows(doc, [mf_row.id])
        reconcile_stopping_sites(doc)
        assert doc.stopping_sites == {}

    def test_repeat_uep_search_reusing_index_zero_keeps_referenced_minimum_stale(
        self, project
    ) -> None:
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site, remove_rows

        _service, doc, host = project
        job = store_grouped_uep_search(
            doc,
            host,
            label="FeO UEP",
            minima=[((0.25, 0.25, 0.25), -16.0, 2), ((0.5, 0.0, 0.0), -15.6, 1)],
        )
        first, _second = _uep_records_of(doc)
        mf_row = add_row_from_stopping_site(doc, first.id, label="UEP field")

        # A repeat search on the same job reuses representative index 0 for a different minimum.
        store_grouped_uep_search(doc, host, job=job, minima=[((0.5, 0.5, 0.0), -16.5, 2)])

        records = _uep_records_of(doc)
        assert len(records) == 2
        stale_old = doc.stopping_sites[first.id]
        new_live = next(record for record in records if record.id != first.id)
        assert stale_old.stale_reason == STALE_UEP_REGROUPED_REASON
        assert new_live.stale_reason == ""
        assert new_live.source_key == f"uep:{job.id}:0"
        # The Magnetic Fields link stays on the original stale minimum, never on the new minimum.
        assert [use.kind for use in site_usage(doc, stale_old)] == [SiteUseKind.MAGNETIC_FIELDS]
        assert site_usage(doc, new_live) == []
        # Idempotent on subsequent reconcile.
        assert reconcile_stopping_sites(doc) == set()

        # Once Magnetic Fields no longer uses the old minimum, reconciliation prunes only the stale record.
        remove_rows(doc, [mf_row.id])
        reconcile_stopping_sites(doc)
        assert [record.id for record in _uep_records_of(doc)] == [new_live.id]

    def test_unverified_generated_uep_site_surfaces_coordinate_warning(self, project) -> None:
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site

        service, doc, host = project
        unverified = MuonSite(
            label="UEP cluster 1",
            generation_method="uep_cluster",
            source_structure_id=host.id,
            initial_fractional_position=[0.25, 0.25, 0.25],
            initial_cartesian_position=[1.0, 1.0, 1.0],
            properties={"source_job_label": "Legacy UEP"},
        )
        verified = MuonSite(
            label="UEP site 2",
            generation_method="uep_cluster",
            source_structure_id=host.id,
            initial_fractional_position=[0.5, 0.0, 0.0],
            initial_cartesian_position=[2.0, 0.0, 0.0],
            properties={"source_job_label": "Modern UEP", "uep_position_frame": "host"},
        )
        doc.sites[unverified.id] = unverified
        doc.sites[verified.id] = verified
        reconcile_stopping_sites(doc)

        rows_by_site = {
            doc.stopping_sites[row.site_id].representative_site_id: row
            for row in site_browser_rows(doc)
        }
        assert rows_by_site[unverified.id].warning_text == UEP_COORDINATE_WARNING
        assert rows_by_site[verified.id].warning_text == ""

        # The warning persists if the unverified site is kept stale for a Magnetic Fields reference.
        add_row_from_stopping_site(doc, rows_by_site[unverified.id].site_id, label="UEP field")
        service.remove_candidate_sites(doc, [unverified.id])
        stale_row = next(
            row
            for row in site_browser_rows(doc)
            if row.stale_reason == STALE_UEP_SITE_REMOVED_REASON
        )
        assert stale_row.warning_text == UEP_COORDINATE_WARNING

    def test_repeat_uep_search_reuses_symmetry_orbits_across_many_clusters(
        self, project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.services import stopping_sites as stopping_sites_mod

        _service, doc, host = project
        # 20 distinct asymmetric-unit positions in the cubic host.
        initial = [
            ((0.08 + 0.02 * i, 0.12 + 0.015 * (i % 5), 0.18 + 0.01 * (i % 4)), -20.0 + 0.1 * i, 1)
            for i in range(20)
        ]
        job = store_grouped_uep_search(
            doc, host, label="Many UEP", minima=initial, tolerance_ang=0.05
        )
        before = _uep_records_of(doc)
        assert len(before) == 20
        expected_names: dict[object, str] = {}
        for index, record in enumerate(before):
            custom = f"UEP custom {index}"
            rename_stopping_site(doc, record.id, custom)
            expected_names[record.id] = custom

        # Repeat search moves every site to its inversion image (1 - x, 1 - y, 1 - z) in reverse order.
        inverted = [
            ((1.0 - pos[0], 1.0 - pos[1], 1.0 - pos[2]), -20.0 + 0.1 * (19 - i), 1)
            for i, (pos, _energy, _count) in enumerate(reversed(initial))
        ]
        calls = 0
        original_orbit = stopping_sites_mod.symmetry_orbit

        def counted_orbit(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_orbit(*args, **kwargs)

        monkeypatch.setattr(stopping_sites_mod, "symmetry_orbit", counted_orbit)
        store_grouped_uep_search(doc, host, job=job, minima=inverted, tolerance_ang=0.05)

        after = {record.id: record for record in _uep_records_of(doc)}
        assert set(after) == set(expected_names)
        for site_id, custom in expected_names.items():
            assert after[site_id].name == custom
        # At most one symmetry_orbit computation per previous record (20, not 20*20=400).
        assert calls <= len(before)

    def test_removed_referenced_generated_uep_site_stays_stale_until_unused(self, project) -> None:
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site, remove_rows

        service, doc, host = project
        site = MuonSite(
            label="UEP site 1",
            generation_method="uep_cluster",
            source_structure_id=host.id,
            initial_fractional_position=[0.25, 0.25, 0.25],
            initial_cartesian_position=[1.0, 1.0, 1.0],
            properties={"source_job_label": "Old UEP", "uep_position_frame": "host"},
        )
        doc.sites[site.id] = site
        reconcile_stopping_sites(doc)
        (record,) = _uep_records_of(doc)
        mf_row = add_row_from_stopping_site(doc, record.id, label="UEP field")

        service.remove_candidate_sites(doc, [site.id])
        assert record.id in doc.stopping_sites
        assert doc.stopping_sites[record.id].stale_reason == STALE_UEP_SITE_REMOVED_REASON

        remove_rows(doc, [mf_row.id])
        reconcile_stopping_sites(doc)
        assert doc.stopping_sites == {}

    def test_uep_selection_eligibility_and_repeated_selection_rules(self, project) -> None:
        _service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        _pin(doc, workspace)
        store_grouped_uep_search(
            doc, host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 3)]
        )
        rows = site_browser_rows(doc)
        relaxed_row = next(row for row in rows if row.name == "8c · site 1")
        other_pinned_row = next(row for row in rows if row.name == "4b · site 2")
        uep_row = next(row for row in rows if row.origin_kind == STOPPING_SITE_UEP_ORIGIN)

        # Default CASTEP workflow request: rejects UEP sites with the relaxed-structure reason.
        castep_req = _request(doc, on_page={str(low_a.id)})
        assert site_selection_reason(doc, uep_row, castep_req) == NEEDS_RELAXED_STRUCTURE_REASON
        assert site_selection_reason(doc, relaxed_row, castep_req) == ON_PAGE_REASON
        assert site_selection_reason(doc, other_pinned_row, castep_req) == ""

        # Magnetic-fields style request: allows both unrelaxed UEP sites and already-selected sites.
        repeated_req = SiteSelectionRequest(
            prompt="Select muon sites",
            on_page=frozenset({str(low_a.id), doc.stopping_sites[uep_row.site_id].source_key}),
            allow_unrelaxed=True,
            allow_already_selected=True,
        )
        assert site_selection_reason(doc, uep_row, repeated_req) == ""
        assert site_selection_reason(doc, relaxed_row, repeated_req) == ""
        assert site_selection_reason(doc, other_pinned_row, repeated_req) == ""

        # Sites already on the page start unticked so opening the picker does not duplicate them,
        # while pinned sites not yet on the page still start ticked.
        assert chosen_source_keys(doc, preselected_sites(doc, rows, repeated_req)) == [str(high.id)]

        # Charge filter "All" includes UEP; specific charge states exclude UEP.
        all_filter = SiteCatalogueFilter(pinned_only=False)
        pos_filter = SiteCatalogueFilter(charge_state=POSITIVE_MUON_CHARGE_STATE, pinned_only=False)
        assert all_filter.matches(uep_row, any_pinned=True)
        assert not pos_filter.matches(uep_row, any_pinned=True)
        assert pos_filter.matches(relaxed_row, any_pinned=True)

    def test_repeat_uep_search_swapping_close_minima_indices_preserves_custom_names(
        self, project
    ) -> None:
        _service, doc, host = project
        pos_a = (0.25, 0.25, 0.25)
        pos_b = (0.30, 0.25, 0.25)  # 0.20 Å away (within tolerance_ang=0.25), distinct energy.
        job = store_grouped_uep_search(
            doc,
            host,
            label="Close UEP",
            minima=[(pos_a, -16.0, 1), (pos_b, -15.2, 1)],
            tolerance_ang=0.25,
        )
        records_before = {
            tuple(round(v, 4) for v in record.fractional_position): record
            for record in _uep_records_of(doc)
        }
        rec_a = records_before[pos_a]
        rec_b = records_before[pos_b]
        rename_stopping_site(doc, rec_a.id, "Minimum Alpha")
        set_site_notes(doc, rec_a.id, "Note Alpha")
        rename_stopping_site(doc, rec_b.id, "Minimum Beta")
        set_site_notes(doc, rec_b.id, "Note Beta")

        # Repeat search swaps result indices (0 <-> 1) without moving either minimum.
        store_grouped_uep_search(
            doc,
            host,
            job=job,
            minima=[(pos_b, -16.0, 1), (pos_a, -15.2, 1)],
            tolerance_ang=0.25,
        )

        records_after = {
            tuple(round(v, 4) for v in record.fractional_position): record
            for record in _uep_records_of(doc)
        }
        assert records_after[pos_a].id == rec_a.id
        assert records_after[pos_a].name == "Minimum Alpha"
        assert records_after[pos_a].notes == "Note Alpha"
        assert records_after[pos_b].id == rec_b.id
        assert records_after[pos_b].name == "Minimum Beta"
        assert records_after[pos_b].notes == "Note Beta"

    def test_magnetic_field_uep_link_stays_only_on_actual_minimum_when_index_reused(
        self, project
    ) -> None:
        _service, doc, host = project
        original_pos = (0.25, 0.25, 0.25)
        nearby_pos = (0.30, 0.25, 0.25)  # 0.20 Å away, within tolerance_ang=0.25.
        job = store_grouped_uep_search(
            doc, host, label="FeO UEP", minima=[(original_pos, -16.0, 1)], tolerance_ang=0.25
        )
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site

        (original_record,) = _uep_records_of(doc)
        add_row_from_stopping_site(doc, original_record.id, label="UEP site 1")

        # Repeat search reuses index 0 for a nearby distinct minimum and moves the original to index 1.
        store_grouped_uep_search(
            doc,
            host,
            job=job,
            minima=[(nearby_pos, -16.5, 1), (original_pos, -15.5, 1)],
            tolerance_ang=0.25,
        )

        records = _uep_records_of(doc)
        assert len(records) == 2
        by_pos = {tuple(round(v, 4) for v in r.fractional_position): r for r in records}
        actual = by_pos[original_pos]
        reused = by_pos[nearby_pos]
        assert actual.id == original_record.id
        assert actual.stale_reason == ""
        assert reused.stale_reason == ""
        assert len(site_usage(doc, actual)) == 1
        assert site_usage(doc, reused) == []

        rows_by_id = {row.site_id: row for row in site_browser_rows(doc)}
        assert len(rows_by_id[actual.id].uses) == 1
        assert rows_by_id[reused.id].uses == ()

    def test_every_magnetic_field_uep_option_including_generated_asymmetric_image_links_to_catalogue(
        self,
        project,
    ) -> None:
        from mufinder.services.magnetic_field_rows import add_row_from_stopping_site
        from mufinder.services.magnetic_field_sites import uep_cluster_muon_site_options
        from mufinder.services.site_generation_service import generate_candidate_sites
        from mufinder.services.uep_results import uep_batch_search

        _service, doc, host = project
        # Raw minimum at (0.75, 0.75, 0.75); centrosymmetric asymmetric-unit rep is (0.25, 0.25, 0.25).
        job = store_grouped_uep_search(
            doc, host, label="Centro UEP", minima=[((0.75, 0.75, 0.75), -16.0, 2)]
        )
        search = uep_batch_search(doc, job.id)
        assert search is not None and search.grouping is not None
        cluster = search.grouping["clusters"][0]
        generate_candidate_sites(
            doc,
            method="uep_clusters",
            parameters={
                "selections": [
                    {
                        "source_key": f"{job.id}:cluster:1",
                        "source_job_id": str(job.id),
                        "fractional_position": cluster["representative_fractional_position"],
                        "cartesian_position": cluster["representative_position_ang"],
                        "generation_method": "uep_cluster",
                        "label": "UEP Site 1",
                        "properties": {"source_job_id": str(job.id), "cluster_index": 1},
                    }
                ]
            },
        )
        reconcile_stopping_sites(doc)
        options = uep_cluster_muon_site_options(doc, host)
        assert {opt.label for opt in options} == {"UEP site 1", "Generated UEP site 1"}

        (live_record,) = _uep_records_of(doc)
        mf_row = add_row_from_stopping_site(doc, live_record.id, label="UEP field")
        assert len(site_usage(doc, live_record)) == 1
        (row,) = site_browser_rows(doc)
        assert row.site_id == live_record.id
        assert len(row.uses) == 1
        assert row.uses[0].row_key == str(mf_row.id)

    def test_reconcile_after_magnetic_field_change_prunes_stale_without_rebuilding_live_sites(
        self, project, monkeypatch
    ) -> None:
        import mufinder.services.stopping_sites as stopping_sites_mod
        from mufinder.services.magnetic_field_rows import (
            add_row_from_stopping_site,
            remove_rows,
            update_row,
        )
        from mufinder.services.stopping_sites import reconcile_after_magnetic_field_change

        _service, doc, host = project
        live_job = store_grouped_uep_search(
            doc, host, label="Live UEP", minima=[((0.25, 0.25, 0.25), -16.0, 2)]
        )
        stale_job = store_grouped_uep_search(
            doc, host, label="Stale UEP", minima=[((0.5, 0.0, 0.0), -15.5, 1)]
        )
        live_record = next(
            r for r in _uep_records_of(doc) if r.representative_job_id == live_job.id
        )
        stale_record = next(
            r for r in _uep_records_of(doc) if r.representative_job_id == stale_job.id
        )
        mf_row = add_row_from_stopping_site(doc, stale_record.id, label="Stale UEP field")
        forget_uep_source_jobs(doc, {stale_job.id})
        assert doc.stopping_sites[stale_record.id].stale_reason

        def fail_full_reconcile(*_args, **_kwargs):
            raise AssertionError("reconcile_stopping_sites should not run on Magnetic Fields edits")

        monkeypatch.setattr(stopping_sites_mod, "reconcile_stopping_sites", fail_full_reconcile)
        monkeypatch.setattr(stopping_sites_mod, "_uep_wyckoff", fail_full_reconcile)

        # Unrelated Magnetic Fields edit while the stale site is still referenced does nothing.
        update_row(doc, mf_row.id, include_equivalent_sites=False)
        assert not reconcile_after_magnetic_field_change(doc)
        assert set(doc.stopping_sites) == {live_record.id, stale_record.id}

        # Removing the row referencing the stale site prunes only the stale record without rebuilding live sites.
        remove_rows(doc, [mf_row.id])
        assert reconcile_after_magnetic_field_change(doc)
        assert set(doc.stopping_sites) == {live_record.id}

    def test_durable_magnetic_field_row_is_sole_source_of_site_usage(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.models import MagneticFieldRow
        from mufinder.services.magnetic_field_rows import update_row
        from mufinder.services.project_service import ProjectService
        from tests.support.structures import silicon_oxide_host

        service = ProjectService()
        doc = service.create_project(tmp_path / "durable_ref.mufinder", "DurableRef")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        site_a = add_relaxed_muon_site(doc, label="Site A")
        site_b = add_relaxed_muon_site(doc, label="Site B")
        job_a = relaxation_job_id(doc, site_a)
        job_b = relaxation_job_id(doc, site_b)
        ws = clustered_workspace(
            host,
            [
                ClusterSpec(1, job_a, (0.25, 0.25, 0.25), 0.0),
                ClusterSpec(2, job_b, (0.5, 0.5, 0.0), 0.1),
            ],
            name="Positive muon",
        )
        store_workspaces(doc, ws)
        reconcile_stopping_sites(doc)
        stop_a = next(s for s in doc.stopping_sites.values() if s.representative_job_id == job_a)
        stop_b = next(s for s in doc.stopping_sites.values() if s.representative_job_id == job_b)

        # Even if stray retired ui_state exists, Used in reads strictly from document.magnetic_field_rows.
        doc.ui_state["magnetic_field_form"] = {
            "selected_muon_site": {
                "source": "relaxation_clustering",
                "label": "Site A",
                "fractional_position": [0.25, 0.25, 0.25],
                "properties": {
                    "workspace": {"id": str(ws["id"])},
                    "cluster": {"representative_job_id": str(job_a)},
                },
            }
        }
        row = MagneticFieldRow(
            label="Migrated row",
            host_structure_id=host.id,
            stopping_site_id=stop_a.id,
            legacy_owner="magnetic_fields",
        )
        doc.magnetic_field_rows[row.id] = row

        assert len(site_usage(doc, stop_a)) == 1
        assert site_usage(doc, stop_b) == []

        # Move the durable row to site B: usage moves cleanly from site A to site B.
        update_row(doc, row.id, stopping_site_id=stop_b.id)
        assert site_usage(doc, stop_a) == []
        assert len(site_usage(doc, stop_b)) == 1
        browser_by_id = {browser_row.site_id: browser_row for browser_row in site_browser_rows(doc)}
        assert browser_by_id[stop_a.id].uses == ()
        assert len(browser_by_id[stop_b.id].uses) == 1
        assert browser_by_id[stop_b.id].uses[0].row_key == str(row.id)

        # Remove site B's backing cluster from the workspace and reconcile: site B MUST stay as stale
        # because the durable row still references it!
        durable_ws = next(iter(doc.analysis_workspaces.values()))
        durable_ws.clustering["result"]["clusters"] = [
            durable_ws.clustering["result"]["clusters"][0]
        ]
        del doc.jobs[job_b]
        reconcile_stopping_sites(doc)
        assert stop_b.id in doc.stopping_sites
        assert doc.stopping_sites[stop_b.id].stale_reason

    # --- preserving custom annotations across cleared groupings ------------------

    def test_clearing_and_reapplying_grouping_preserves_custom_name_notes_and_id(
        self, project
    ) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state

        _service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        first, second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Interstitial A")
        assert set_site_notes(doc, first.id, "Near the O plane")
        assert set_site_notes(doc, second.id, "High-energy site")

        cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
        store_workspaces(doc, cleared)

        # While ungrouped, the catalogue holds only clean single-relaxation records (no leaks).
        assert _clusters(doc) == []
        singles = _singles(doc)
        assert {record.representative_job_id for record in singles} == {
            relaxation_job_id(doc, low_a),
            relaxation_job_id(doc, _low_b),
            relaxation_job_id(doc, high),
        }
        assert all(not record.name_is_custom and record.notes == "" for record in singles)
        # Idempotent while ungrouped.
        assert reconcile_stopping_sites(doc) == set()

        _regroup(
            doc,
            cleared,
            [
                ClusterSpec(5, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.4, "4b"),
                ClusterSpec(3, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
            ],
        )

        restored_first, restored_second = _clusters(doc)
        assert (
            restored_first.id,
            restored_first.name,
            restored_first.name_is_custom,
            restored_first.notes,
        ) == (first.id, "Interstitial A", True, "Near the O plane")
        assert (
            restored_second.id,
            restored_second.name,
            restored_second.name_is_custom,
            restored_second.notes,
        ) == (second.id, "4b · site 2", False, "High-energy site")
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()

    def test_removing_unrelated_relaxation_preserves_surviving_annotations_and_prunes_removed(
        self,
        project,
    ) -> None:
        from mufinder.services.analysis_workspaces import (
            find_analysis_workspace,
            remove_relaxations_from_workspace,
        )

        _service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        first, second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Interstitial A")
        assert set_site_notes(doc, first.id, "Keep this")
        assert rename_stopping_site(doc, second.id, "Removed site")
        assert set_site_notes(doc, second.id, "Should prune")

        # Removing ``high`` from the workspace clears the grouping, keeps ``first``, and prunes ``second``.
        result = remove_relaxations_from_workspace(
            doc, workspace["id"], [relaxation_job_id(doc, high)]
        )
        assert result is not None and result.grouping_cleared is True
        (ws_entity,) = doc.analysis_workspaces.values()
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]
        assert reconcile_stopping_sites(doc) == set()

        # Even if ``high`` is added back and clustered, only ``first`` restores its old annotations.
        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        updated["job_ids"] = sorted(
            [str(relaxation_job_id(doc, low_a)), str(relaxation_job_id(doc, high))]
        )
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        restored_first, fresh_second = _clusters(doc)
        assert (restored_first.id, restored_first.name, restored_first.notes) == (
            first.id,
            "Interstitial A",
            "Keep this",
        )
        # The record follows ``high`` out of the analysis and back; its annotation was pruned.
        assert fresh_second.id == second.id
        assert (fresh_second.name, fresh_second.name_is_custom, fresh_second.notes) == (
            "4b · site 2",
            False,
            "",
        )
        assert reconcile_stopping_sites(doc) == set()

    def test_removing_unrelated_relaxation_job_preserves_surviving_cluster_annotations(
        self,
        project,
    ) -> None:
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        first, second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        assert set_site_notes(doc, first.id, "Low energy")
        assert rename_stopping_site(doc, second.id, "Transient")

        remove_relaxation_jobs(doc, high)

        (ws_entity,) = doc.analysis_workspaces.values()
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]

        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(
            doc,
            updated,
            [ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c")],
        )
        (restored,) = _clusters(doc)
        assert (restored.id, restored.name, restored.notes) == (
            first.id,
            "Ground state",
            "Low energy",
        )
        assert reconcile_stopping_sites(doc) == set()

    @pytest.mark.parametrize(
        ("new_position", "within_tolerance"),
        [
            ((0.26, 0.25, 0.25), True),  # 0.05 Å <= 0.25 Å tolerance
            ((0.55, 0.55, 0.55), False),  # > 0.25 Å tolerance
        ],
    )
    def test_removing_multimember_representative_restores_by_position_within_tolerance(
        self, project, new_position: tuple[float, float, float], within_tolerance: bool
    ) -> None:
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert first.member_job_ids == [
            relaxation_job_id(doc, low_a),
            relaxation_job_id(doc, low_b),
        ]
        assert rename_stopping_site(doc, first.id, "Ground state")
        assert set_site_notes(doc, first.id, "Confirmed by dipolar field")

        remove_relaxation_jobs(doc, low_a)

        # ``low_b`` still survives in the workspace, so cluster 1's annotation is remembered.
        (ws_entity,) = doc.analysis_workspaces.values()
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]

        # ``low_b``'s own record while ungrouped: the cluster it now represents takes it.
        (low_b_record,) = [r for r in _singles(doc) if r.representative_site_id == low_b.id]
        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), new_position, 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        restored, _other = _clusters(doc)
        assert restored.id == low_b_record.id
        if within_tolerance:
            assert (restored.name, restored.name_is_custom, restored.notes) == (
                "Ground state",
                True,
                "Confirmed by dipolar field",
            )
        else:
            assert (restored.name, restored.name_is_custom, restored.notes) == (
                "8c · site 1",
                False,
                "",
            )
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()

    def test_two_workspaces_sharing_relaxations_isolate_preserved_annotations(
        self, project
    ) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state

        _service, doc, host = project
        low_a, _low_b, high, ws1 = two_site_project(doc, host)
        ws1["name"] = "Analysis 1"
        ws2 = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
            name="Analysis 2",
        )
        store_workspaces(doc, ws1, ws2)

        r1 = next(
            r
            for r in _clusters(doc)
            if str(r.workspace_id) == ws1["id"]
            and r.representative_job_id == relaxation_job_id(doc, low_a)
        )
        r2 = next(
            r
            for r in _clusters(doc)
            if str(r.workspace_id) == ws2["id"]
            and r.representative_job_id == relaxation_job_id(doc, low_a)
        )
        assert rename_stopping_site(doc, r1.id, "WS1 Alpha")
        assert set_site_notes(doc, r1.id, "Note from WS1")
        assert rename_stopping_site(doc, r2.id, "WS2 Beta")
        assert set_site_notes(doc, r2.id, "Note from WS2")

        # Clear WS1 while WS2 stays grouped: WS2 is untouched and no Not grouped record leaks WS1's text.
        ws1_cleared = {**ws1, "clustering": cleared_clustering_state(ws1["clustering"])}
        store_workspaces(doc, ws1_cleared, ws2)

        assert doc.stopping_sites[r2.id].name == "WS2 Beta"
        assert doc.stopping_sites[r2.id].notes == "Note from WS2"
        assert r1.id not in doc.stopping_sites
        assert all(
            single.representative_job_id != relaxation_job_id(doc, low_a)
            for single in _singles(doc)
        )

        # Clear WS2 as well: Not grouped single-relaxation site stays clean (no leaked custom name/notes).
        ws2_cleared = {**ws2, "clustering": cleared_clustering_state(ws2["clustering"])}
        store_workspaces(doc, ws1_cleared, ws2_cleared)
        low_a_single = next(
            single
            for single in _singles(doc)
            if single.representative_job_id == relaxation_job_id(doc, low_a)
        )
        assert (low_a_single.name, low_a_single.name_is_custom, low_a_single.notes) == (
            "low_a",
            False,
            "",
        )

        # Re-apply clustering to WS1 first, then WS2: each restores its own annotations. The
        # relaxation's one ungrouped record (``r2``'s) goes to the analysis that groups it first.
        regroup_payload = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )["clustering"]
        ws1_regrouped = {**ws1_cleared, "clustering": regroup_payload}
        store_workspaces(doc, ws1_regrouped, ws2_cleared)
        (ws1_low_a,) = [
            r
            for r in _clusters(doc)
            if str(r.workspace_id) == ws1["id"]
            and r.representative_job_id == relaxation_job_id(doc, low_a)
        ]
        assert (ws1_low_a.id, ws1_low_a.name, ws1_low_a.notes) == (
            r2.id,
            "WS1 Alpha",
            "Note from WS1",
        )

        ws2_regrouped = {**ws2_cleared, "clustering": regroup_payload}
        store_workspaces(doc, ws1_regrouped, ws2_regrouped)
        (ws2_low_a,) = [
            r
            for r in _clusters(doc)
            if str(r.workspace_id) == ws2["id"]
            and r.representative_job_id == relaxation_job_id(doc, low_a)
        ]
        assert (ws2_low_a.name, ws2_low_a.notes) == ("WS2 Beta", "Note from WS2")
        assert doc.stopping_sites[r2.id].name == "WS1 Alpha"
        assert reconcile_stopping_sites(doc) == set()

    def test_deleting_workspace_or_removing_all_members_cleans_up_preserved_annotations(
        self,
        project,
    ) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state
        from mufinder.services.analysis_workspaces import (
            delete_analysis_workspace,
            remove_relaxations_from_workspace,
        )

        _service, doc, host = project
        low_a, low_b, _high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Cluster 1")
        assert set_site_notes(doc, first.id, "Notes 1")

        # Clear grouping, then remove both members of cluster 1: annotation is pruned cleanly.
        cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
        store_workspaces(doc, cleared)
        (ws_entity,) = doc.analysis_workspaces.values()
        assert len(ws_entity.preserved_site_annotations) == 1

        remove_relaxations_from_workspace(
            doc, workspace["id"], [relaxation_job_id(doc, low_a), relaxation_job_id(doc, low_b)]
        )
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()

        # Delete workspace after clearing with a remembered annotation: entity and records vanish cleanly.
        ws_to_delete = clustered_workspace(
            host,
            [ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c")],
            name="Temporary",
        )
        store_workspaces(doc, ws_to_delete)
        (temp_site,) = _clusters(doc)
        assert rename_stopping_site(doc, temp_site.id, "Temp custom")
        store_workspaces(
            doc,
            {**ws_to_delete, "clustering": cleared_clustering_state(ws_to_delete["clustering"])},
        )
        assert len(next(iter(doc.analysis_workspaces.values())).preserved_site_annotations) == 1

        assert delete_analysis_workspace(doc, ws_to_delete["id"]) == []
        assert doc.analysis_workspaces == {}
        assert _clusters(doc) == []
        assert reconcile_stopping_sites(doc) == set()

    def test_preserved_annotations_round_trip_across_save_and_reload(self, project) -> None:
        from uuid import UUID

        from mufinder.services.analysis_grouping import cleared_clustering_state
        from mufinder.services.analysis_workspaces import find_analysis_workspace
        from mufinder.services.project_service import UnsavedChanges

        service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Persisted Site")
        assert set_site_notes(doc, first.id, "Survives reload")

        cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
        store_workspaces(doc, cleared)
        service.save_project(doc)

        reloaded = service.load_project(doc.project_root)
        ws_uuid = UUID(str(workspace["id"]))
        assert service.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert reconcile_stopping_sites(reloaded) == set()
        preserved_before = list(reloaded.analysis_workspaces[ws_uuid].preserved_site_annotations)
        assert [entry["site_id"] for entry in preserved_before] == [str(first.id)]
        assert reconcile_stopping_sites(reloaded) == set()
        assert reloaded.analysis_workspaces[ws_uuid].preserved_site_annotations == preserved_before

        reloaded_ws = find_analysis_workspace(reloaded, workspace["id"])
        assert reloaded_ws is not None
        _regroup(
            reloaded,
            reloaded_ws,
            [
                ClusterSpec(1, relaxation_job_id(reloaded, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(reloaded, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        restored = reloaded.stopping_sites[first.id]
        assert (restored.name, restored.name_is_custom, restored.notes) == (
            "Persisted Site",
            True,
            "Survives reload",
        )
        assert reloaded.analysis_workspaces[ws_uuid].preserved_site_annotations == []

        service.save_project(reloaded)
        reloaded_after = service.load_project(doc.project_root)
        assert service.unsaved_changes(reloaded_after) is UnsavedChanges.NONE
        assert reloaded_after.stopping_sites[first.id].name == "Persisted Site"
        assert reloaded_after.stopping_sites[first.id].notes == "Survives reload"
        assert reloaded_after.analysis_workspaces[ws_uuid].preserved_site_annotations == []
        assert reconcile_stopping_sites(reloaded_after) == set()

    def test_downstream_kept_stale_record_avoids_duplicate_id_and_preserves_on_row_removal(
        self,
        project,
    ) -> None:
        from mufinder.domain.models import MagneticFieldRow
        from mufinder.services.analysis_workspaces import find_analysis_workspace
        from mufinder.services.magnetic_field_rows import remove_rows
        from mufinder.services.stopping_sites import reconcile_after_magnetic_field_change

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Kept Site")
        assert set_site_notes(doc, first.id, "Referenced downstream")

        # Hyperfine row keeps ``first`` alive as a stale orphan when ``low_a`` leaves; no duplicate in workspace.
        hyperfine = _use_in_hyperfine(doc, first.source_key)
        remove_relaxation_jobs(doc, low_a)
        assert first.id in doc.stopping_sites
        assert doc.stopping_sites[first.id].stale_reason == STALE_RELAXATION_REASON
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []

        # Removing the Hyperfine row while still ungrouped prunes the stale record and captures its annotations.
        del doc.calculations[hyperfine.id]
        reconcile_stopping_sites(doc)
        assert first.id not in doc.stopping_sites
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]

        # Re-clustering restores the custom name and notes via surviving member ``low_b``,
        # on ``low_b``'s own record: the record follows the relaxation that represents it.
        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        (restored,) = [
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, low_b)
        ]
        assert restored.id != first.id
        first = restored
        assert (restored.name, restored.name_is_custom, restored.notes) == (
            "Kept Site",
            True,
            "Referenced downstream",
        )

        # Now verify the same flow for a Magnetic Fields row pruned via reconcile_after_magnetic_field_change.
        low_c = add_relaxed_muon_site(doc, label="low_c", total_energy=-99.998)
        bind_muon_relaxation_row(
            doc, low_c, doc.jobs[relaxation_job_id(doc, low_c)], POSITIVE_MUON_CHARGE_STATE
        )
        updated2 = find_analysis_workspace(doc, workspace["id"])
        assert updated2 is not None
        updated2["job_ids"] = sorted(
            [
                str(relaxation_job_id(doc, low_b)),
                str(relaxation_job_id(doc, low_c)),
                str(relaxation_job_id(doc, high)),
            ]
        )
        regrouped2 = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        regrouped2["clustering"]["result"]["cluster_labels"] = [1, 1, 2]
        for cluster in regrouped2["clustering"]["result"]["clusters"]:
            cluster["representative_index"] = 0 if cluster["cluster_index"] == 1 else 2
        updated2["clustering"] = regrouped2["clustering"]
        store_workspaces(doc, updated2)

        mf_row = MagneticFieldRow(
            label="Field row",
            host_structure_id=host.id,
            stopping_site_id=first.id,
        )
        doc.magnetic_field_rows[mf_row.id] = mf_row
        remove_relaxation_jobs(doc, low_b)
        assert first.id in doc.stopping_sites
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []

        remove_rows(doc, [mf_row.id])
        assert reconcile_after_magnetic_field_change(doc) is True
        assert first.id not in doc.stopping_sites
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]

        updated3 = find_analysis_workspace(doc, workspace["id"])
        assert updated3 is not None
        _regroup(
            doc,
            updated3,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_c), (0.265, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        (restored_again,) = [
            r for r in _clusters(doc) if r.representative_job_id == relaxation_job_id(doc, low_c)
        ]
        assert (restored_again.name, restored_again.name_is_custom, restored_again.notes) == (
            "Kept Site",
            True,
            "Referenced downstream",
        )
        assert reconcile_stopping_sites(doc) == set()

    def test_preserved_annotation_mints_fresh_id_when_saved_id_collides(self, project) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = two_site_project(doc, host)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Custom Alpha")
        assert set_site_notes(doc, first.id, "Custom note")

        cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
        store_workspaces(doc, cleared)
        # Force an existing live single-relaxation record to hold the remembered UUID.
        (ws_entity,) = doc.analysis_workspaces.values()
        colliding_id = next(
            single.id for single in _singles(doc) if single.representative_site_id == low_b.id
        )
        ws_entity.preserved_site_annotations[0]["site_id"] = str(colliding_id)

        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )

        restored, _other = _clusters(doc)
        assert restored.id != colliding_id
        assert colliding_id in doc.stopping_sites
        assert (restored.name, restored.name_is_custom, restored.notes) == (
            "Custom Alpha",
            True,
            "Custom note",
        )
        assert reconcile_stopping_sites(doc) == set()

    def test_exact_preserved_representative_match_beats_nearby_kept_stale_record(
        self, project
    ) -> None:
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a = add_relaxed_muon_site(doc, label="low_a", total_energy=-100.0)
        low_b = add_relaxed_muon_site(doc, label="low_b", total_energy=-99.9)
        workspace = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, low_b), (0.25, 0.25, 0.25), 0.1, "8c"),
            ],
        )
        store_workspaces(doc, workspace)
        rec_a, rec_b = _clusters(doc)
        assert rename_stopping_site(doc, rec_a.id, "Site A")
        assert set_site_notes(doc, rec_a.id, "Note A")
        assert rename_stopping_site(doc, rec_b.id, "Site B")
        assert set_site_notes(doc, rec_b.id, "Note B")

        # Downstream row keeps rec_b alive as a nearby stale orphan when low_b is removed.
        _use_in_hyperfine(doc, rec_b.source_key)
        remove_relaxation_jobs(doc, low_b)
        assert rec_b.id in doc.stopping_sites
        assert doc.stopping_sites[rec_b.id].stale_reason == STALE_RELAXATION_REASON
        (ws_entity,) = doc.analysis_workspaces.values()
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(rec_a.id)
        ]

        # Regrouping low_a must restore Site A by exact representative_job_id, not steal nearby Site B.
        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(
            doc,
            updated,
            [ClusterSpec(1, relaxation_job_id(doc, low_a), (0.26, 0.25, 0.25), 0.0, "8c")],
        )
        live_clusters = [record for record in _clusters(doc) if not record.stale_reason]
        assert len(live_clusters) == 1
        assert (
            live_clusters[0].id,
            live_clusters[0].name,
            live_clusters[0].notes,
        ) == (rec_a.id, "Site A", "Note A")
        assert doc.stopping_sites[rec_b.id].name == "Site B"
        assert doc.stopping_sites[rec_b.id].stale_reason == STALE_RELAXATION_REASON
        assert reconcile_stopping_sites(doc) == set()

    def test_clearing_with_host_or_charge_change_rejects_old_annotations_and_skips_superseded_stale(
        self,
        project,
    ) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state

        service, doc, host = project
        low_a, low_b, high, workspace = two_site_project(doc, host)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Old Host Site")
        assert set_site_notes(doc, first.id, "Do not carry across host")

        # Clear grouping AND change host_structure_id in the same store call.
        other_host = host_structure()
        service.add_structure(doc, other_host)
        store_workspaces(
            doc,
            {
                **workspace,
                "host_structure_id": str(other_host.id),
                "clustering": cleared_clustering_state(workspace["clustering"]),
            },
        )
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []

        # Same for clearing grouping AND switching charge_state in one call.
        ws_charge = clustered_workspace(
            host,
            [ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c")],
        )
        store_workspaces(doc, ws_charge)
        (charge_site,) = _clusters(doc)
        assert rename_stopping_site(doc, charge_site.id, "Positive Only")
        store_workspaces(
            doc,
            {
                **ws_charge,
                "charge_state": MUONIUM_CHARGE_STATE,
                "clustering": cleared_clustering_state(ws_charge["clustering"]),
            },
        )
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []

        # A STALE_REGROUPED_REASON orphan must not be captured or resurrected when later pruned.
        ws_regroup = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        ws_regroup["job_ids"] = sorted(
            str(relaxation_job_id(doc, site)) for site in (low_a, low_b, high)
        )
        store_workspaces(doc, ws_regroup)
        old_first, _old_second = _clusters(doc)
        assert rename_stopping_site(doc, old_first.id, "Superseded Name")
        assert set_site_notes(doc, old_first.id, "Old grouping")
        hyperfine = _use_in_hyperfine(doc, old_first.source_key)

        # Regroup away from low_a to a far-away cluster so old_first becomes STALE_REGROUPED_REASON.
        _regroup(
            doc,
            ws_regroup,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.8, 0.8, 0.8), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        assert doc.stopping_sites[old_first.id].stale_reason == STALE_REGROUPED_REASON

        # Clear the grouping and remove the Hyperfine row so old_first is pruned.
        cleared_ws = {
            **ws_regroup,
            "clustering": cleared_clustering_state(ws_regroup["clustering"]),
        }
        del doc.calculations[hyperfine.id]
        store_workspaces(doc, cleared_ws)
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()

    def test_replacing_all_members_and_regrouping_in_one_step_does_not_reuse_old_annotation(
        self,
        project,
    ) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state

        _service, doc, host = project
        low_a, low_b, _high, workspace = two_site_project(doc, host)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Old Member Site")
        assert set_site_notes(doc, first.id, "Belongs to low_a only")

        cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
        store_workspaces(doc, cleared)
        (ws_entity,) = doc.analysis_workspaces.values()
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]

        # Replace job_ids with low_b (dropping low_a) and apply a new grouping at the same position in one step.
        replacement = clustered_workspace(
            host,
            [ClusterSpec(1, relaxation_job_id(doc, low_b), (0.25, 0.25, 0.25), 0.0, "8c")],
        )
        store_workspaces(
            doc,
            {
                **cleared,
                "job_ids": [str(relaxation_job_id(doc, low_b))],
                "clustering": replacement["clustering"],
            },
        )
        (fresh,) = _clusters(doc)
        assert fresh.id != first.id
        assert (fresh.name, fresh.name_is_custom, fresh.notes) == ("8c · site 1", False, "")
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()

    def test_magnetic_field_prune_retains_orphan_when_context_build_fails(
        self, project, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from mufinder.domain.models import MagneticFieldRow
        from mufinder.services import stopping_sites as stopping_sites_mod
        from mufinder.services.magnetic_field_rows import remove_rows
        from mufinder.services.stopping_sites import reconcile_after_magnetic_field_change

        _service, doc, host = project
        low_a, _low_b, _high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Keep Me")
        assert set_site_notes(doc, first.id, "Do not lose on error")

        mf_row = MagneticFieldRow(
            label="Field row", host_structure_id=host.id, stopping_site_id=first.id
        )
        doc.magnetic_field_rows[mf_row.id] = mf_row
        remove_relaxation_jobs(doc, low_a)
        assert first.id in doc.stopping_sites
        remove_rows(doc, [mf_row.id])

        with monkeypatch.context() as mp:
            mp.setattr(
                stopping_sites_mod,
                "_context",
                lambda _doc: (_ for _ in ()).throw(RuntimeError("context failed")),
            )
            with caplog.at_level("ERROR"):
                assert reconcile_after_magnetic_field_change(doc) is False
            # Orphan stays intact so a retry can capture its annotations cleanly.
            assert first.id in doc.stopping_sites
            (ws_entity,) = doc.analysis_workspaces.values()
            assert ws_entity.preserved_site_annotations == []

        assert reconcile_after_magnetic_field_change(doc) is True
        assert first.id not in doc.stopping_sites
        assert [entry["site_id"] for entry in ws_entity.preserved_site_annotations] == [
            str(first.id)
        ]

    def test_preserved_annotation_survives_reload_when_site_id_collides_with_another_record(
        self,
        project,
    ) -> None:
        from uuid import UUID

        from mufinder.services.analysis_grouping import cleared_clustering_state
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        service, doc, host = project
        low_a, low_b, high, workspace = two_site_project(doc, host)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Survives Collision")
        assert set_site_notes(doc, first.id, "Keep notes across reload")

        cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
        store_workspaces(doc, cleared)
        ws_uuid = UUID(str(workspace["id"]))
        colliding_id = next(
            single.id for single in _singles(doc) if single.representative_site_id == low_b.id
        )
        doc.analysis_workspaces[ws_uuid].preserved_site_annotations[0]["site_id"] = str(
            colliding_id
        )

        # Reconciling, saving, and reloading while ungrouped must keep the custom annotations.
        assert reconcile_stopping_sites(doc) == set()
        assert len(doc.analysis_workspaces[ws_uuid].preserved_site_annotations) == 1
        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)
        assert len(reloaded.analysis_workspaces[ws_uuid].preserved_site_annotations) == 1
        assert colliding_id in reloaded.stopping_sites

        # Regrouping restores name and notes with a fresh UUID while leaving the colliding record intact.
        reloaded_ws = find_analysis_workspace(reloaded, workspace["id"])
        assert reloaded_ws is not None
        _regroup(
            reloaded,
            reloaded_ws,
            [
                ClusterSpec(1, relaxation_job_id(reloaded, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(reloaded, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        restored, _other = _clusters(reloaded)
        assert restored.id != colliding_id
        assert colliding_id in reloaded.stopping_sites
        assert (restored.name, restored.name_is_custom, restored.notes) == (
            "Survives Collision",
            True,
            "Keep notes across reload",
        )
        assert reconcile_stopping_sites(reloaded) == set()

    def test_superseded_stale_cluster_is_not_archived_after_representative_removal(
        self, project
    ) -> None:
        from mufinder.services.analysis_grouping import cleared_clustering_state
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert first.member_job_ids == [
            relaxation_job_id(doc, low_a),
            relaxation_job_id(doc, low_b),
        ]
        assert rename_stopping_site(doc, first.id, "Superseded C")
        assert set_site_notes(doc, first.id, "Dropped by regrouping")

        # Path 1: regroup away from C while downstream holds it (marks superseded),
        # then remove rep low_a (clears grouping & changes stale_reason to STALE_RELAXATION_REASON),
        # then remove downstream row while low_b survives -> C must NOT be archived or restored.
        hyperfine = _use_in_hyperfine(doc, first.source_key)
        _regroup(
            doc,
            workspace,
            [ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b")],
        )
        assert doc.stopping_sites[first.id].stale_reason == STALE_REGROUPED_REASON
        assert doc.stopping_sites[first.id].grouping.get("superseded") is True

        # Grouping containing only {"superseded": True} still renders "—" in Site catalogue facts.
        doc.stopping_sites[first.id].grouping = {"superseded": True}
        (stale_row,) = [row for row in site_browser_rows(doc) if row.site_id == first.id]
        assert dict(stale_row.facts[0])["Grouped by"] == "—"

        remove_relaxation_jobs(doc, low_a)
        assert doc.stopping_sites[first.id].stale_reason == STALE_RELAXATION_REASON
        assert doc.stopping_sites[first.id].grouping.get("superseded") is True

        del doc.calculations[hyperfine.id]
        reconcile_stopping_sites(doc)
        assert first.id not in doc.stopping_sites
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []

        updated = find_analysis_workspace(doc, workspace["id"])
        assert updated is not None
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        fresh, _other = _clusters(doc)
        assert fresh.id != first.id
        assert (fresh.name, fresh.name_is_custom, fresh.notes) == ("8c · site 1", False, "")

        # Path 2: remove representative first (STALE_RELAXATION_REASON), regroup without C
        # (marks superseded), clear grouping, then remove downstream row while another member survives.
        low_c = add_relaxed_muon_site(doc, label="low_c", total_energy=-99.998)
        bind_muon_relaxation_row(
            doc, low_c, doc.jobs[relaxation_job_id(doc, low_c)], POSITIVE_MUON_CHARGE_STATE
        )
        updated2 = find_analysis_workspace(doc, workspace["id"])
        assert updated2 is not None
        updated2["job_ids"] = sorted(
            str(relaxation_job_id(doc, site)) for site in (low_b, low_c, high)
        )
        regrouped2 = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        regrouped2["clustering"]["result"]["cluster_labels"] = [1, 1, 2]
        for cluster in regrouped2["clustering"]["result"]["clusters"]:
            cluster["representative_index"] = 0 if cluster["cluster_index"] == 1 else 2
        updated2["clustering"] = regrouped2["clustering"]
        store_workspaces(doc, updated2)

        second_c, _ = _clusters(doc)
        assert rename_stopping_site(doc, second_c.id, "Superseded Later")
        assert set_site_notes(doc, second_c.id, "Regrouped away after removal")
        hyperfine2 = _use_in_hyperfine(doc, second_c.source_key)

        remove_relaxation_jobs(doc, low_b)
        assert doc.stopping_sites[second_c.id].stale_reason == STALE_RELAXATION_REASON
        assert not doc.stopping_sites[second_c.id].grouping.get("superseded")

        updated3 = find_analysis_workspace(doc, workspace["id"])
        assert updated3 is not None
        _regroup(
            doc,
            updated3,
            [ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b")],
        )
        assert doc.stopping_sites[second_c.id].grouping.get("superseded") is True

        updated4 = find_analysis_workspace(doc, workspace["id"])
        assert updated4 is not None
        store_workspaces(
            doc, {**updated4, "clustering": cleared_clustering_state(updated4["clustering"])}
        )
        del doc.calculations[hyperfine2.id]
        reconcile_stopping_sites(doc)
        assert second_c.id not in doc.stopping_sites
        (ws_entity,) = doc.analysis_workspaces.values()
        assert ws_entity.preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()

    def test_reconcile_failure_in_later_workspace_does_not_clear_earlier_preserved_annotations(
        self, project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from uuid import UUID

        from mufinder.services import stopping_sites as stopping_sites_mod
        from mufinder.services.analysis_grouping import cleared_clustering_state

        _service, doc, host = project
        low_a, _low_b, high, ws1 = two_site_project(doc, host)
        ws1["name"] = "Analysis 1"
        ws2 = clustered_workspace(
            host,
            [ClusterSpec(1, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.0, "4b")],
            name="Analysis 2",
        )
        store_workspaces(doc, ws1, ws2)

        r1 = next(
            record
            for record in _clusters(doc)
            if str(record.workspace_id) == ws1["id"]
            and record.representative_job_id == relaxation_job_id(doc, low_a)
        )
        assert rename_stopping_site(doc, r1.id, "Must Survive Failure")
        assert set_site_notes(doc, r1.id, "Retryable note")

        ws1_cleared = {**ws1, "clustering": cleared_clustering_state(ws1["clustering"])}
        store_workspaces(doc, ws1_cleared, ws2)
        ws1_uuid = UUID(str(ws1["id"]))
        ws2_uuid = UUID(str(ws2["id"]))
        assert [
            entry["site_id"]
            for entry in doc.analysis_workspaces[ws1_uuid].preserved_site_annotations
        ] == [str(r1.id)]

        # Put ws1's new grouping on the workspace entity directly, then inject a failure on ws2.
        doc.analysis_workspaces[ws1_uuid].clustering = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )["clustering"]

        real_cluster_records = stopping_sites_mod._cluster_records

        def fail_on_ws2(document, workspace, *args, **kwargs):
            if workspace.id == ws2_uuid:
                raise RuntimeError("ws2 failed")
            return real_cluster_records(document, workspace, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(stopping_sites_mod, "_cluster_records", fail_on_ws2)
            with pytest.raises(RuntimeError, match="ws2 failed"):
                reconcile_stopping_sites(doc)

        # ws1's remembered annotations were NOT cleared before document.stopping_sites was published.
        assert [
            entry["site_id"]
            for entry in doc.analysis_workspaces[ws1_uuid].preserved_site_annotations
        ] == [str(r1.id)]

        # Retrying after ws2 is healthy restores ws1's custom name, notes, and ID cleanly.
        reconcile_stopping_sites(doc)
        restored = doc.stopping_sites[r1.id]
        assert (restored.name, restored.name_is_custom, restored.notes) == (
            "Must Survive Failure",
            True,
            "Retryable note",
        )
        assert doc.analysis_workspaces[ws1_uuid].preserved_site_annotations == []
        assert reconcile_stopping_sites(doc) == set()


def _complete_relaxation_for_site(
    doc,
    host,
    site: MuonSite,
    *,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    energy: float = -99.5,
    muon_frac: tuple[float, float, float] = (0.5, 0.25, 0.25),
    host_drift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Job:
    from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
    from mufinder.domain.models import CalculationRun, Result, Structure
    from mufinder.services.site_relaxations import record_site_relaxation

    calc_type = MUON_RELAXATION_CALC_TYPES[charge_state]
    drifted_host_positions = [
        [(pos[i] + host_drift[i]) % 1.0 for i in range(3)] for pos in host.fractional_positions
    ]
    drifted_muon = [(muon_frac[i] + host_drift[i]) % 1.0 for i in range(3)]
    relaxed_structure = Structure(
        label=f"{site.label}_{charge_state}_relaxed",
        lattice_vectors=[list(row) for row in host.lattice_vectors],
        species=[*host.species, "H:mu"],
        fractional_positions=[*drifted_host_positions, drifted_muon],
        origin="muon_relaxation",
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed_structure.id] = relaxed_structure
    job = Job(
        label=f"relax_{site.label}_{charge_state}",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=calc_type,
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job.id] = job
    run = CalculationRun(
        job_id=job.id,
        status=JobStatus.COMPLETED,
        convergence_achieved=True,
    )
    result = Result(
        calculation_run_id=run.id,
        result_type=calc_type,
        derived_structure_ids=[relaxed_structure.id],
        data={
            "total_energy_eV": energy,
            "muon_final_fractional_position_host": list(drifted_muon),
        },
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    bind_muon_relaxation_row(doc, site, job, charge_state)
    record_site_relaxation(
        doc,
        site,
        run,
        job,
        total_energy_eV=energy,
        fractional_position=drifted_muon,
    )
    return job


class TestStoppingSitesTransitionStatesAndPromotion:
    def test_transition_state_reconciliation_unrelaxed_staged_relaxed_drift_removed_and_delta_e(
        self,
        project,
    ) -> None:
        from mufinder.domain.models import STOPPING_SITE_TRANSITION_STATE_ORIGIN
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            default_transition_state_name,
        )

        service, doc, host = project
        # Add one equilibrium stopping site as ground-state reference at -100.0 eV.
        eq_site = add_relaxed_muon_site(doc, label="eq_ground", total_energy=-100.0)
        reconcile_stopping_sites(doc)

        # 1. Unrelaxed TS pre-stamps source_key_charge_state and reconciles with pinned=False.
        ts_record = create_transition_state_site(
            doc,
            (0.5, 0.25, 0.25),
            label="ts_bridge",
            notes="Initial guess",
        )
        original_id = ts_record.id
        original_key = ts_record.source_key
        assert ts_record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert ts_record.pinned is False
        assert ts_record.relative_energy_ev is None
        assert ts_record.grouping.get("ts_stage") == "unrelaxed"
        assert ts_record.name == default_transition_state_name(ts_record.wyckoff_label, 1)
        assert original_key == str(ts_record.representative_site_id)
        assert reconcile_stopping_sites(doc) == set()

        # 2. Staged TS keeps the exact same UUID, source_key, and notes.
        ts_site = doc.sites[ts_record.representative_site_id]
        ts_site.status = "staged"
        reconcile_stopping_sites(doc)
        staged = doc.stopping_sites[original_id]
        assert staged.source_key == original_key
        assert staged.grouping.get("ts_stage") == "staged"
        assert staged.notes == "Initial guess"
        assert staged.pinned is False

        # 3. Relaxed TS with rigid host drift (+0.08, -0.05, +0.03) removes drift via
        # host_frame_muon_fractional and computes ΔE against comparable equilibrium ground state.
        # Use a matching equilibrium site with relaxation definition row for comparability.
        doc.sites.pop(eq_site.id)
        reconcile_stopping_sites(doc)
        eq_clean = MuonSite(
            label="eq_clean",
            source_structure_id=host.id,
            initial_fractional_position=[0.25, 0.25, 0.25],
        )
        doc.sites[eq_clean.id] = eq_clean
        _complete_relaxation_for_site(
            doc, host, eq_clean, energy=-100.0, muon_frac=(0.25, 0.25, 0.25)
        )
        _complete_relaxation_for_site(
            doc,
            host,
            ts_site,
            energy=-99.55,
            muon_frac=(0.5, 0.25, 0.25),
            host_drift=(0.08, 0.95, 0.03),
        )
        reconcile_stopping_sites(doc)
        relaxed = doc.stopping_sites[original_id]
        assert relaxed.source_key == original_key  # canonical source key never shifted!
        assert relaxed.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert relaxed.grouping.get("ts_stage") == "relaxed"
        assert relaxed.pinned is False
        assert relaxed.notes == "Initial guess"
        assert relaxed.fractional_position == pytest.approx([0.5, 0.25, 0.25], abs=1e-5)
        assert relaxed.relative_energy_ev == pytest.approx(0.45)
        assert reconcile_stopping_sites(doc) == set()

        # Save/load/reconcile round-trip is idempotent.
        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)
        assert original_id in reloaded.stopping_sites
        assert (
            reloaded.stopping_sites[original_id].origin_kind
            == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        )
        assert reloaded.stopping_sites[original_id].source_key == original_key
        assert reconcile_stopping_sites(reloaded) == set()

    @pytest.mark.parametrize(
        "completion_order",
        [
            (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
            (MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE),
        ],
        ids=["mu_plus_first", "muonium_first"],
    )
    def test_charge_qualified_dual_state_site_stopping_and_ts_across_both_completion_orders(
        self, project, completion_order: tuple[str, str]
    ) -> None:
        from mufinder.domain.models import (
            SITE_KIND_TRANSITION_STATE,
            STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
            STOPPING_SITE_TRANSITION_STATE_ORIGIN,
        )
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            set_stopping_site_kind,
        )

        service, doc, host = project
        dual_site = MuonSite(
            label="dual_1",
            source_structure_id=host.id,
            initial_fractional_position=[0.5, 0.25, 0.25],
        )
        doc.sites[dual_site.id] = dual_site
        for charge in completion_order:
            _complete_relaxation_for_site(
                doc,
                host,
                dual_site,
                charge_state=charge,
                energy=-100.0 if charge == POSITIVE_MUON_CHARGE_STATE else -98.0,
            )
        reconcile_stopping_sites(doc)

        records_for_site = [
            rec for rec in doc.stopping_sites.values() if rec.representative_site_id == dual_site.id
        ]
        assert len(records_for_site) == 2
        mu0_record = next(
            rec for rec in records_for_site if rec.charge_state == MUONIUM_CHARGE_STATE
        )
        mu_plus_record = next(
            rec for rec in records_for_site if rec.charge_state == POSITIVE_MUON_CHARGE_STATE
        )
        assert rename_stopping_site(doc, mu0_record.id, "Neutral Saddle")

        outcome = set_stopping_site_kind(doc, mu0_record.id, SITE_KIND_TRANSITION_STATE)
        assert outcome.changed is True
        assert (
            doc.stopping_sites[mu0_record.id].origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        )
        assert doc.stopping_sites[mu0_record.id].name == "Neutral Saddle"
        assert doc.stopping_sites[mu0_record.id].pinned is False
        assert (
            doc.stopping_sites[mu_plus_record.id].origin_kind
            == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        )
        assert reconcile_stopping_sites(doc) == set()

        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)
        assert (
            reloaded.stopping_sites[mu0_record.id].origin_kind
            == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        )
        assert (
            reloaded.stopping_sites[mu_plus_record.id].origin_kind
            == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        )
        assert reconcile_stopping_sites(reloaded) == set()

        # Also verify unrelaxed positive_muon TS keeps bare key even if muonium finishes relaxing first!
        ts_unrel = create_transition_state_site(
            doc, (0.25, 0.5, 0.25), charge_state=POSITIVE_MUON_CHARGE_STATE, label="pre_stamped_ts"
        )
        pre_site = doc.sites[ts_unrel.representative_site_id]
        _complete_relaxation_for_site(
            doc, host, pre_site, charge_state=MUONIUM_CHARGE_STATE, energy=-97.5
        )
        reconcile_stopping_sites(doc)
        assert doc.stopping_sites[ts_unrel.id].source_key == str(pre_site.id)
        assert doc.stopping_sites[ts_unrel.id].origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        mu0_eq = stopping_site_by_key(doc, f"{pre_site.id}:muonium")
        assert mu0_eq is not None
        assert mu0_eq.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN

    def test_usage_index_tracks_energy_barriers_saddle_links_and_retains_orphan_ts(
        self, project
    ) -> None:
        from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
        from mufinder.services.stopping_sites import (
            STALE_TRANSITION_STATE_REMOVED_REASON,
            create_transition_state_site,
        )

        _service, doc, _host = project
        ts_record = create_transition_state_site(doc, (0.5, 0.25, 0.25), label="ts_linked")

        doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {
            "generated_sources": [
                {
                    "key": "path_1",
                    "label": "A_to_B_path1",
                    "saddle_site_id": str(ts_record.id),
                    "saddle_source_key": ts_record.source_key,
                }
            ],
            "row_settings": {
                "path_1": {
                    "saddle_site_id": str(ts_record.id),
                    "saddle_source_key": ts_record.source_key,
                }
            },
        }

        uses = site_usage(doc, ts_record)
        assert len(uses) == 1
        assert uses[0].kind is SiteUseKind.ENERGY_BARRIERS
        assert uses[0].row_key == "path_1"

        # Removing the underlying MuonSite retains the TS record as a stale orphan while linked.
        doc.sites.pop(ts_record.representative_site_id)
        reconcile_stopping_sites(doc)
        assert ts_record.id in doc.stopping_sites
        assert (
            doc.stopping_sites[ts_record.id].stale_reason == STALE_TRANSITION_STATE_REMOVED_REASON
        )

        # Clearing the saddle link allows reconciliation to prune the orphan cleanly.
        doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {"generated_sources": [], "row_settings": {}}
        reconcile_stopping_sites(doc)
        assert ts_record.id not in doc.stopping_sites

    def test_site_catalogue_filter_kind_selection_accepted_kinds_and_diamond_survey_layer(
        self,
        project,
    ) -> None:
        from mufinder.services.project_survey import SurveyMarkerKind
        from mufinder.services.stopping_sites import (
            NEEDS_RELAXED_STRUCTURE_REASON,
            STOPPING_SITE_NOT_ACCEPTED_REASON,
            TRANSITION_STATE_NOT_ACCEPTED_REASON,
            create_transition_state_site,
            relaxed_site_selection_reason,
        )

        _service, doc, host = project
        _low_a, _low_b, _high, workspace = two_site_project(doc, host)
        _pin(doc, workspace)
        ts_unrel = create_transition_state_site(doc, (0.5, 0.25, 0.25), label="ts_unrel")
        ts_rel = create_transition_state_site(doc, (0.25, 0.5, 0.25), label="ts_rel")
        _complete_relaxation_for_site(
            doc,
            host,
            doc.sites[ts_rel.representative_site_id],
            energy=-99.4,
            muon_frac=(0.25, 0.5, 0.25),
        )
        reconcile_stopping_sites(doc)

        rows = site_browser_rows(doc)
        any_pinned = any(row.pinned for row in rows)
        assert any_pinned is True

        # Filter kind="transition_states" ignores pinned_only so transition states are never hidden.
        ts_filter = SiteCatalogueFilter(pinned_only=True, kind="transition_states")
        shown_ts = [row for row in rows if ts_filter.matches(row, any_pinned=any_pinned)]
        assert {row.site_id for row in shown_ts} == {ts_unrel.id, ts_rel.id}

        eq_filter = SiteCatalogueFilter(pinned_only=False, kind="stopping_sites")
        shown_eq = [row for row in rows if eq_filter.matches(row, any_pinned=any_pinned)]
        assert ts_unrel.id not in {row.site_id for row in shown_eq}
        assert ts_rel.id not in {row.site_id for row in shown_eq}

        assert store_site_catalogue_filter(doc, ts_filter) is True
        assert site_catalogue_filter(doc, rows).kind == "transition_states"
        assert ts_filter.cleared().kind == "all"

        # Survey layer uses diamond shape and transition_state_marker color_role for transition states.
        layer = site_catalogue_survey_layer(rows)
        assert layer is not None
        ts_markers = [m for m in layer.markers if m.kind is SurveyMarkerKind.TRANSITION_STATE]
        eq_markers = [m for m in layer.markers if m.kind is SurveyMarkerKind.SITE]
        assert len(ts_markers) == 2
        assert all(
            m.shape == "diamond" and m.color_role == "transition_state_marker" for m in ts_markers
        )
        assert all(m.shape == "sphere" for m in eq_markers)

        # SiteSelectionRequest.accepted_kinds gates stopping sites vs transition states cleanly.
        row_by_id = {row.site_id: row for row in rows}
        eq_row = next(row for row in rows if row.site_id not in (ts_unrel.id, ts_rel.id))
        ts_unrel_row = row_by_id[ts_unrel.id]
        ts_rel_row = row_by_id[ts_rel.id]

        eq_only_req = SiteSelectionRequest("Select stopping sites")
        assert site_selection_reason(doc, eq_row, eq_only_req) == ""
        assert (
            site_selection_reason(doc, ts_rel_row, eq_only_req)
            == TRANSITION_STATE_NOT_ACCEPTED_REASON
        )

        ts_relaxed_req = SiteSelectionRequest(
            "Select relaxed transition state",
            accepted_kinds="transition_states",
            allow_unrelaxed=False,
        )
        assert (
            site_selection_reason(doc, eq_row, ts_relaxed_req) == STOPPING_SITE_NOT_ACCEPTED_REASON
        )
        assert (
            site_selection_reason(doc, ts_unrel_row, ts_relaxed_req)
            == NEEDS_RELAXED_STRUCTURE_REASON
        )
        assert site_selection_reason(doc, ts_rel_row, ts_relaxed_req) == ""

        phonon_all_req = SiteSelectionRequest(
            "Select phonon sources",
            reason=relaxed_site_selection_reason(doc, include_unrelaxed_transition_states=True),
            accepted_kinds="all",
            allow_unrelaxed=True,
        )
        assert site_selection_reason(doc, eq_row, phonon_all_req) == ""
        assert site_selection_reason(doc, ts_rel_row, phonon_all_req) == ""
        assert site_selection_reason(doc, ts_unrel_row, phonon_all_req) == ""

    def test_transactional_set_stopping_site_kind_bidirectional_detaches_workspaces_and_marks_stale(
        self, project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.domain.models import (
            MagneticFieldRow,
            Result,
            SITE_KIND_STOPPING_SITE,
            SITE_KIND_TRANSITION_STATE,
            STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
            STOPPING_SITE_TRANSITION_STATE_ORIGIN,
            magnetic_field_row_owner,
        )
        from mufinder.services import stopping_sites as stopping_sites_mod
        from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
        from mufinder.services.stopping_sites import (
            STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON,
            STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON,
            create_transition_state_site,
            set_stopping_site_kind,
        )
        from mufinder.workflow.energy_barriers import (
            NUDGED_ELASTIC_BAND_CALC_TYPE,
            TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
        )
        from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE, HYPERFINE_SET_CALC_TYPE

        service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        _pin(doc, workspace)
        cluster_a, cluster_b = _clusters(doc)
        assert rename_stopping_site(doc, cluster_a.id, "Ground Site")
        assert set_site_notes(doc, cluster_a.id, "Sibling note must survive")
        assert rename_stopping_site(doc, cluster_b.id, "Bridge Site")
        assert set_site_notes(doc, cluster_b.id, "Suspect saddle")

        # Downstream rows referencing cluster_b:
        # 1. Hyperfine: unsubmitted row on active def + completed historical job on another def.
        hf_unsubmitted = _use_in_hyperfine(doc, cluster_b.source_key)
        hf_done_job = Job(
            label="hf_done",
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type=HYPERFINE_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        doc.jobs[hf_done_job.id] = hf_done_job
        hf_done_def = CalculationDefinition(
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type=HYPERFINE_SET_CALC_TYPE,
            parameters={
                "configuration": {"selected_sources": [cluster_b.source_key]},
                "job_ids_by_label": {cluster_b.source_key: str(hf_done_job.id)},
            },
        )
        doc.calculations[hf_done_def.id] = hf_done_def

        # 2. Magnetic Fields: one unsubmitted row + one row with completed Result.
        mf_unsubmitted = MagneticFieldRow(label="MF unsubmitted", stopping_site_id=cluster_b.id)
        mf_completed = MagneticFieldRow(label="MF completed", stopping_site_id=cluster_b.id)
        doc.magnetic_field_rows[mf_unsubmitted.id] = mf_unsubmitted
        doc.magnetic_field_rows[mf_completed.id] = mf_completed
        mf_res = Result(
            result_type="magnetic_field",
            data={"owner": magnetic_field_row_owner(mf_completed.id), "magnitude_T": 0.42},
        )
        doc.results[mf_res.id] = mf_res

        # 3. Energy Barriers: one unsubmitted path + one completed NEB path.
        neb_done_job = Job(
            label="neb_done",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        doc.jobs[neb_done_job.id] = neb_done_job
        eb_def = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            parameters={"job_ids_by_label": {"path_done": str(neb_done_job.id)}},
        )
        doc.calculations[eb_def.id] = eb_def
        doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {
            "generated_sources": [
                {
                    "key": "path_unsubmitted",
                    "label": "A_to_B_path1",
                    "reactant_site_id": str(low_a.id),
                    "product_site_id": str(high.id),
                    "reactant_job_id": str(relaxation_job_id(doc, low_a)),
                    "product_job_id": str(relaxation_job_id(doc, high)),
                    "charge_state": POSITIVE_MUON_CHARGE_STATE,
                },
                {
                    "key": "path_done",
                    "label": "A_to_B_done",
                    "reactant_site_id": str(low_a.id),
                    "product_site_id": str(high.id),
                    "reactant_job_id": str(relaxation_job_id(doc, low_a)),
                    "product_job_id": str(relaxation_job_id(doc, high)),
                    "charge_state": POSITIVE_MUON_CHARGE_STATE,
                },
            ],
            "row_settings": {},
        }

        # Test transactional rollback on unexpected error first.
        with monkeypatch.context() as mp:
            mp.setattr(
                stopping_sites_mod,
                "reconcile_stopping_sites",
                lambda _doc: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            with pytest.raises(RuntimeError, match="boom"):
                set_stopping_site_kind(doc, cluster_b.id, SITE_KIND_TRANSITION_STATE)
        assert doc.stopping_sites[cluster_b.id].origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
        assert doc.stopping_sites[cluster_b.id].pinned is True
        assert doc.magnetic_field_rows[mf_unsubmitted.id].last_error == ""

        # Perform real reclassification: stopping_site -> transition_state.
        to_ts = set_stopping_site_kind(doc, cluster_b.id, SITE_KIND_TRANSITION_STATE)
        assert to_ts.changed is True
        assert to_ts.detached_workspace_ids
        assert to_ts.cleared_pin_charges == (POSITIVE_MUON_CHARGE_STATE,)

        reclassified = doc.stopping_sites[cluster_b.id]
        assert reclassified.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert (reclassified.name, reclassified.name_is_custom, reclassified.notes) == (
            "Bridge Site",
            True,
            "Suspect saddle",
        )
        assert reclassified.pinned is False
        assert reclassified.workspace_id is None

        # Sibling Cluster A keeps its custom annotation on its own record, which the
        # cleared workspace then no longer remembers.
        ws_entity = next(iter(doc.analysis_workspaces.values()))
        assert relaxation_job_id(doc, high) not in ws_entity.job_ids
        assert [
            (r.name, r.notes)
            for r in doc.stopping_sites.values()
            if r.notes == "Sibling note must survive"
        ] == [("Ground Site", "Sibling note must survive")]
        assert not any(
            entry.get("name") == "Ground Site" for entry in ws_entity.preserved_site_annotations
        )

        # Unsubmitted downstream rows marked stale; completed historical rows preserved!
        hf_rows_unsub = relaxed_site_rows(doc, hf_unsubmitted)
        assert hf_rows_unsub[0].stale_reason == STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
        hf_rows_done = relaxed_site_rows(doc, hf_done_def)
        assert hf_rows_done[0].has_job is True and hf_rows_done[0].stale_reason == ""
        assert (
            doc.magnetic_field_rows[mf_unsubmitted.id].last_error
            == STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
        )
        assert doc.magnetic_field_rows[mf_completed.id].last_error == ""
        eb_sources = doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"]
        assert eb_sources[0]["stale_reason"] == STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
        assert "stale_reason" not in eb_sources[1]

        # 2-pass reconcile & save/load idempotence.
        assert reconcile_stopping_sites(doc) == set()
        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)
        assert reconcile_stopping_sites(reloaded) == set()
        assert reloaded.stopping_sites[cluster_b.id].name == "Bridge Site"
        assert (
            reloaded.stopping_sites[cluster_b.id].origin_kind
            == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        )

        # Link reclassified TS as a saddle on an unsubmitted path, then reclassify BACK -> stopping_site.
        eb_sources[0]["saddle_site_id"] = str(cluster_b.id)
        eb_sources[0]["saddle_source_key"] = reclassified.source_key
        to_eq = set_stopping_site_kind(doc, cluster_b.id, SITE_KIND_STOPPING_SITE)
        assert to_eq.changed is True
        back = doc.stopping_sites[cluster_b.id]
        assert back.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        assert (back.name, back.name_is_custom, back.notes) == (
            "Bridge Site",
            True,
            "Suspect saddle",
        )
        assert eb_sources[0]["saddle_stale_reason"] == STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON
        assert "stale_reason" not in eb_sources[0]
        assert doc.magnetic_field_rows[mf_unsubmitted.id].last_error == ""
        assert reconcile_stopping_sites(doc) == set()

        # Unrelaxed TS cannot be reclassified to stopping_site.
        unrel_ts = create_transition_state_site(doc, (0.5, 0.5, 0.0), label="unrel_ts")
        with pytest.raises(ValueError, match="structurally relaxed"):
            set_stopping_site_kind(doc, unrel_ts.id, SITE_KIND_STOPPING_SITE)

    def test_promote_neb_peak_to_transition_state_commits_distorted_supercell_and_rejects_invalid(
        self,
        project,
    ) -> None:
        from uuid import UUID

        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.domain.models import Result
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        _service, doc, host = project
        lat = tuple(tuple(float(v) for v in row) for row in host.lattice_vectors)
        base_host_frac = np.asarray(host.fractional_positions, dtype=float)
        # Distort first host atom slightly at the peak image to prove distorted supercell is committed.
        peak_host_frac = base_host_frac.copy()
        peak_host_frac[0] = (peak_host_frac[0] + np.array([0.02, -0.01, 0.0])) % 1.0

        def _make_img(
            label: str,
            rc: float,
            energy: float,
            host_f: np.ndarray,
            mu_f: tuple[float, float, float],
        ):
            cart_host = tuple(
                tuple(float(v) for v in row)
                for row in (host_f @ np.asarray(host.lattice_vectors)).tolist()
            )
            cart_mu = tuple(
                float(v) for v in (np.asarray(mu_f) @ np.asarray(host.lattice_vectors)).tolist()
            )
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=lat,
                species=(*host.species, "H:mu"),
                cartesian_positions=(*cart_host, cart_mu),
                forces=tuple((0.0, 0.0, 0.0) for _ in range(len(host.species) + 1)),
            )

        neb_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.42},
        )
        doc.results[neb_result.id] = neb_result

        # 1. Scalar-only legacy NEB result (no images, no .ts path) is rejected cleanly.
        structures_before = set(doc.structures)
        sites_before = set(doc.sites)
        with pytest.raises(ValueError, match="scalar-only"):
            promote_neb_peak_to_transition_state(doc, neb_result)
        assert set(doc.structures) == structures_before
        assert set(doc.sites) == sites_before

        # 2. Fewer than 3 images is rejected.
        two_images = [
            _make_img("REA", 0.0, -100.0, base_host_frac, (0.25, 0.25, 0.25)),
            _make_img("PRO", 1.0, -99.8, base_host_frac, (0.75, 0.25, 0.25)),
        ]
        with pytest.raises(ValueError, match="at least 3"):
            promote_neb_peak_to_transition_state(doc, neb_result, images=two_images)

        # 3. Endpoint maximum (or tie with endpoint) is rejected.
        endpoint_max_images = [
            _make_img("REA", 0.0, -99.0, base_host_frac, (0.25, 0.25, 0.25)),
            _make_img("TST", 0.5, -99.5, peak_host_frac, (0.50, 0.25, 0.25)),
            _make_img("PRO", 1.0, -100.0, base_host_frac, (0.75, 0.25, 0.25)),
        ]
        with pytest.raises(ValueError, match="strict interior"):
            promote_neb_peak_to_transition_state(doc, neb_result, images=endpoint_max_images)
        assert set(doc.structures) == structures_before

        # 4. Valid 5-image path with strict interior peak at index 2 commits distorted supercell.
        valid_images = [
            _make_img("REA", 0.0, -100.0, base_host_frac, (0.25, 0.25, 0.25)),
            _make_img("TST", 0.25, -99.7, base_host_frac, (0.37, 0.25, 0.25)),
            _make_img("TST", 0.50, -99.58, peak_host_frac, (0.50, 0.25, 0.25)),
            _make_img("TST", 0.75, -99.75, base_host_frac, (0.63, 0.25, 0.25)),
            _make_img("PRO", 1.0, -100.0, base_host_frac, (0.75, 0.25, 0.25)),
        ]
        promoted = promote_neb_peak_to_transition_state(
            doc, neb_result, images=valid_images, name="Promoted Peak"
        )
        assert promoted.name == "Promoted Peak"
        assert promoted.pinned is False
        seed_id = UUID(str(promoted.grouping["seed_structure_id"]))
        committed = doc.structures[seed_id]
        assert committed.fractional_positions[0] == pytest.approx(
            peak_host_frac[0].tolist(), abs=1e-6
        )
        phonon_cand = phonon_source_candidate_by_key(doc, promoted.source_key)
        assert phonon_cand is not None
        assert phonon_cand.structure.id == seed_id
        assert reconcile_stopping_sites(doc) == set()

        # 5. Also verify direct ts_path parsing from the repository's synthetic neb_path.ts fixture.
        from pathlib import Path

        fixture_ts = Path(__file__).resolve().parents[1] / "fixtures" / "neb_path.ts"
        promoted_from_file = promote_neb_peak_to_transition_state(
            doc, neb_result, ts_path=fixture_ts, label="ts_from_file"
        )
        assert promoted_from_file.pinned is False
        assert promoted_from_file.grouping.get("ts_origin") == "neb_peak"
        assert UUID(str(promoted_from_file.grouping["seed_structure_id"])) in doc.structures
        assert reconcile_stopping_sites(doc) == set()

    @pytest.mark.parametrize(
        ("log", "charge_state", "converged"),
        [
            ({}, None, True),
            ({"climbing_images": (2,)}, None, False),
            ({"climbing_images": (4,)}, None, False),
            ({"climbing_images": (2, 3)}, None, False),
            ({"climbing_images": ()}, None, False),
            ({"converged": False}, None, False),
            (None, None, False),
            ({}, "muonium", False),
        ],
        ids=[
            "converged",
            "image-before",
            "image-after",
            "two-images",
            "no-image",
            "unconverged",
            "no-log",
            "other-charge",
        ],
    )
    def test_a_saved_peak_is_a_converged_neb_peak_only_when_its_log_shows_it(
        self, project, tmp_path: Path, log, charge_state, converged: bool
    ) -> None:
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from tests.support.energy_barriers import NEB_TS_FIXTURE, add_band, write_neb_log

        service, doc, _host = project
        ts_path = tmp_path / "barrier.ts"
        ts_path.write_bytes(NEB_TS_FIXTURE.read_bytes())
        if log is not None:
            write_neb_log(ts_path, **log)
        _job, result = add_band(service, doc, ts_path)

        saved = promote_neb_peak_to_transition_state(doc, result, charge_state=charge_state)

        candidate = phonon_source_candidate_by_key(doc, saved.source_key)
        assert candidate.is_unrelaxed is True
        assert candidate.is_converged_neb_peak is converged
        stage = "converged_neb_peak" if converged else "unrelaxed"
        assert saved.grouping["ts_stage"] == stage
        (row,) = site_browser_rows(doc)
        origin = "Converged NEB peak" if converged else "Unrelaxed transition state"
        assert dict(row.facts[0])["Origin"].startswith(origin)

    @pytest.mark.parametrize("stem", ["barrier", "barrier_farm001"])
    @pytest.mark.parametrize(
        ("param", "tolerance"),
        [
            ("TSSEARCH_FORCE_TOL : 0.08 eV/ang\n", 0.08),
            ("TSSEARCH_FORCE_TOL : 0.001 HA/BOHR\n", 0.0514221),
            ("TASK : TRANSITIONSTATESEARCH\n", None),
            (None, None),
        ],
        ids=["ev", "atomic-units", "not-given", "no-param"],
    )
    def test_a_converged_neb_peak_records_the_tolerance_its_run_was_given(
        self, project, tmp_path: Path, stem: str, param: str | None, tolerance: float | None
    ) -> None:
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from tests.support.energy_barriers import NEB_TS_FIXTURE, add_band, write_neb_log

        service, doc, _host = project
        ts_path = tmp_path / f"{stem}.ts"
        ts_path.write_bytes(NEB_TS_FIXTURE.read_bytes())
        write_neb_log(ts_path)
        if param is not None:
            (tmp_path / "barrier.param").write_text(param, encoding="utf-8")
        _job, result = add_band(service, doc, ts_path)

        saved = promote_neb_peak_to_transition_state(doc, result)

        candidate = phonon_source_candidate_by_key(doc, saved.source_key)
        assert candidate.is_converged_neb_peak is True
        assert candidate.neb_force_tolerance_eV_per_A == pytest.approx(tolerance, rel=1e-5)

    def test_a_converged_neb_peak_survives_reopening_and_ends_when_it_moves(
        self, project, tmp_path: Path
    ) -> None:
        from mufinder.services.stopping_sites import (
            nudge_transition_state_off_ridge,
            promote_neb_peak_to_transition_state,
        )
        from tests.support.energy_barriers import NEB_TS_FIXTURE, add_band, write_neb_log

        service, doc, _host = project
        ts_path = tmp_path / "barrier.ts"
        ts_path.write_bytes(NEB_TS_FIXTURE.read_bytes())
        log = write_neb_log(ts_path)
        _job, result = add_band(service, doc, ts_path)
        saved = promote_neb_peak_to_transition_state(doc, result)
        service.save_project(doc)
        log.unlink()

        def _is_peak(document, key: str) -> bool:
            return phonon_source_candidate_by_key(document, key).is_converged_neb_peak

        doc = service.load_project(doc.project_root)
        reconcile_stopping_sites(doc)
        assert _is_peak(doc, saved.source_key)
        assert doc.stopping_sites[saved.id].grouping["ts_stage"] == "converged_neb_peak"

        nudge = {
            "mode_vectors_cartesian": [[0.0, 1.0, 0.0]],
            "hop_tangent_cartesian": [1.0, 0.0, 0.0],
        }
        child = nudge_transition_state_off_ridge(doc, saved.id, **nudge)
        assert not _is_peak(doc, child.source_key)
        assert _is_peak(doc, saved.source_key)
        moved = nudge_transition_state_off_ridge(doc, saved.id, in_place=True, **nudge)
        assert not _is_peak(doc, moved.source_key)
        assert doc.stopping_sites[moved.id].grouping["ts_stage"] == "unrelaxed"

    def test_a_promoted_peak_keeps_the_energy_barriers_drift_free_position(self, project) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.domain.models import Result
        from mufinder.science.energy_barriers import drift_free_muon_host_fractional
        from mufinder.science.muon_distortion import host_frame_muon_fractional
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE
        from tests.support.structures import relaxed_muon_supercell, rigidly_drifted

        _service, doc, host = project
        # Every host ion drifted 0.05 Å and one pushed 0.3 Å more: the median drift is
        # the 0.05 Å shift, the gated centroid is not.
        peak = rigidly_drifted(
            relaxed_muon_supercell(
                host, (2, 2, 2), (0.5, 0.25, 0.25), {(0.0, 0.0, 0.0): (0.3, 0.0, 0.0)}
            ),
            (0.05, 0.0, 0.0),
        )
        lattice = np.asarray(peak.lattice_vectors, dtype=float)
        cartesian = np.asarray(peak.fractional_positions, dtype=float) @ lattice
        images = [
            TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=coordinate,
                energy=energy,
                lattice_vectors=tuple(tuple(float(v) for v in row) for row in lattice),
                species=tuple(peak.species),
                cartesian_positions=tuple(tuple(float(v) for v in row) for row in cartesian),
                forces=tuple((0.0, 0.0, 0.0) for _ in peak.species),
            )
            for label, coordinate, energy in (
                ("REA", 0.0, -100.0),
                ("TST", 0.5, -99.5),
                ("PRO", 1.0, -100.0),
            )
        ]
        neb_result = Result(result_type=NUDGED_ELASTIC_BAND_CALC_TYPE, data={})
        doc.results[neb_result.id] = neb_result
        assert drift_free_muon_host_fractional(host, peak) != pytest.approx(
            host_frame_muon_fractional(host, peak), abs=1e-4
        )

        promoted = promote_neb_peak_to_transition_state(doc, neb_result, images=images)

        assert promoted.fractional_position == pytest.approx(
            list(drift_free_muon_host_fractional(host, peak)), abs=1e-9
        )

    def test_nudge_transition_state_off_ridge_creates_child_and_invalidates_in_place(
        self, project
    ) -> None:
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            nudge_transition_state_off_ridge,
        )

        _service, doc, host = project
        ridge = create_transition_state_site(doc, (0.5, 0.5, 0.5), label="ridge_ts")
        ridge_fp = phonon_source_candidate_by_key(doc, ridge.source_key).geometry_fingerprint

        # Child nudge preserves original ridge site and displaces muon along transverse imaginary mode.
        child = nudge_transition_state_off_ridge(
            doc,
            ridge.id,
            mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            hop_tangent_cartesian=[1.0, 0.0, 0.0],
            step_ang=0.1,
            direction_sign=1,
            name="Off-ridge TS",
        )
        assert child.id != ridge.id
        assert child.name == "Off-ridge TS"
        assert child.pinned is False
        child_fp = phonon_source_candidate_by_key(doc, child.source_key).geometry_fingerprint
        assert child_fp != ridge_fp
        assert doc.stopping_sites[ridge.id].fractional_position == pytest.approx([0.5, 0.5, 0.5])

        # In-place nudge updates the record's coordinates and geometry fingerprint directly.
        updated = nudge_transition_state_off_ridge(
            doc,
            ridge.id,
            mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            hop_tangent_cartesian=[1.0, 0.0, 0.0],
            step_ang=0.15,
            direction_sign=-1,
            in_place=True,
        )
        assert updated.id == ridge.id
        assert (
            phonon_source_candidate_by_key(doc, updated.source_key).geometry_fingerprint != ridge_fp
        )
        assert reconcile_stopping_sites(doc) == set()

    def test_nudge_in_place_unbinds_only_target_charge_and_keeps_history_and_other_charge(
        self,
        project,
    ) -> None:
        from mufinder.domain.models import (
            SITE_KIND_TRANSITION_STATE,
            STOPPING_SITE_TRANSITION_STATE_ORIGIN,
            set_site_kind_for_charge,
        )
        from mufinder.services.project_summary import latest_run_for_job, muon_relaxation_row_jobs
        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            completed_muon_relaxation_sources,
            eligible_phonon_source_candidates,
            eligible_quantum_source_candidates,
            phonon_source_candidate_by_key,
        )
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            nudge_transition_state_off_ridge,
        )
        from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE

        _service, doc, host = project
        # Equilibrium ground state so relaxed TS gets a finite ΔE.
        eq_site = MuonSite(
            label="eq_ref",
            source_structure_id=host.id,
            initial_fractional_position=[0.25, 0.25, 0.25],
        )
        doc.sites[eq_site.id] = eq_site
        _complete_relaxation_for_site(
            doc, host, eq_site, energy=-100.0, muon_frac=(0.25, 0.25, 0.25)
        )

        # Create a TS relaxed in BOTH positive_muon (primary) and muonium (secondary row).
        ts_pos = create_transition_state_site(
            doc, (0.5, 0.5, 0.5), charge_state=POSITIVE_MUON_CHARGE_STATE, label="dual_ridge"
        )
        muon_site = doc.sites[ts_pos.representative_site_id]
        set_site_kind_for_charge(muon_site, MUONIUM_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        pos_job = _complete_relaxation_for_site(
            doc,
            host,
            muon_site,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            energy=-99.5,
            muon_frac=(0.5, 0.5, 0.5),
        )
        mu0_job = _complete_relaxation_for_site(
            doc,
            host,
            muon_site,
            charge_state=MUONIUM_CHARGE_STATE,
            energy=-98.5,
            muon_frac=(0.5, 0.5, 0.5),
        )
        reconcile_stopping_sites(doc)
        ts_pos_relaxed = doc.stopping_sites[ts_pos.id]
        ts_mu0_relaxed = next(
            rec
            for rec in doc.stopping_sites.values()
            if rec.representative_site_id == muon_site.id
            and rec.charge_state == MUONIUM_CHARGE_STATE
        )
        assert ts_pos_relaxed.grouping.get("ts_stage") == "relaxed"
        assert ts_pos_relaxed.relative_energy_ev == pytest.approx(0.5)
        assert ts_mu0_relaxed.grouping.get("ts_stage") == "relaxed"

        # Case 1: Nudge positive_muon (primary) in-place!
        nudged_pos = nudge_transition_state_off_ridge(
            doc,
            ts_pos.id,
            mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            hop_tangent_cartesian=[1.0, 0.0, 0.0],
            step_ang=0.12,
            direction_sign=1,
            in_place=True,
        )
        assert nudged_pos.id == ts_pos.id
        assert nudged_pos.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert nudged_pos.grouping.get("ts_stage") == "unrelaxed"
        assert nudged_pos.representative_job_id is None
        assert nudged_pos.relative_energy_ev is None
        # Positive muon TS disappears from relaxed-only candidates and becomes an UnrelaxedTransitionStateSource.
        relaxed_keys = {cand.key for cand in eligible_quantum_source_candidates(doc)}
        assert nudged_pos.source_key not in relaxed_keys
        assert ts_mu0_relaxed.source_key in relaxed_keys  # muonium relaxation stays intact!
        pos_phonon_cand = phonon_source_candidate_by_key(doc, nudged_pos.source_key)
        assert isinstance(pos_phonon_cand, UnrelaxedTransitionStateSource)
        # Historical Job / CalculationRun / Result stay in document and never leak into eq clustering!
        assert pos_job.id in doc.jobs
        assert latest_run_for_job(doc, pos_job.id) is not None
        relax_rows = [
            row
            for defn in doc.calculations.values()
            if defn.calc_type == MUON_RELAXATION_DEFINITION_CALC_TYPE
            for row in muon_relaxation_row_jobs(doc, defn)
        ]
        eq_clustering_jobs = {
            src.job_id
            for src in completed_muon_relaxation_sources(
                doc,
                relax_rows,
                run_for_job=lambda jid: latest_run_for_job(doc, jid),
                total_energy_for_job=lambda _jid: -99.5,
            )
        }
        assert pos_job.id not in eq_clustering_jobs
        assert mu0_job.id not in eq_clustering_jobs

        # Even if the underlying MuonSite is later deleted or reclassified to stopping_site,
        # the superseded saddle relaxation row MUST stay excluded from equilibrium clustering!
        from mufinder.domain.models import SITE_KIND_STOPPING_SITE

        set_site_kind_for_charge(muon_site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_STOPPING_SITE)
        eq_after_reclass = {
            src.job_id
            for src in completed_muon_relaxation_sources(
                doc,
                relax_rows,
                run_for_job=lambda jid: latest_run_for_job(doc, jid),
                total_energy_for_job=lambda _jid: -99.5,
            )
        }
        assert pos_job.id not in eq_after_reclass
        set_site_kind_for_charge(muon_site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)

        # Also verify deletion of the site still keeps superseded rows out of equilibrium clustering.
        saved_site = doc.sites.pop(muon_site.id)
        try:
            eq_after_delete = {
                src.job_id
                for src in completed_muon_relaxation_sources(
                    doc,
                    relax_rows,
                    run_for_job=lambda jid: latest_run_for_job(doc, jid),
                    total_energy_for_job=lambda _jid: -99.5,
                )
            }
            assert pos_job.id not in eq_after_delete
        finally:
            doc.sites[saved_site.id] = saved_site

        # Case 2: Also nudge the secondary muonium TS in-place while another site is relaxed!
        # Re-relax positive_muon so it holds site.relaxation_run_id again, then nudge muonium.
        _complete_relaxation_for_site(
            doc,
            host,
            muon_site,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            energy=-99.4,
            muon_frac=(0.5, 0.52, 0.5),
        )
        reconcile_stopping_sites(doc)
        nudged_mu0 = nudge_transition_state_off_ridge(
            doc,
            ts_mu0_relaxed.id,
            mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            hop_tangent_cartesian=[1.0, 0.0, 0.0],
            step_ang=0.12,
            direction_sign=-1,
            in_place=True,
        )
        assert nudged_mu0.id == ts_mu0_relaxed.id
        assert nudged_mu0.grouping.get("ts_stage") == "unrelaxed"
        assert nudged_mu0.representative_job_id is None
        assert nudged_mu0.relative_energy_ev is None
        relaxed_keys_after = {cand.key for cand in eligible_quantum_source_candidates(doc)}
        assert ts_pos.source_key in relaxed_keys_after  # positive_muon stayed relaxed!
        assert nudged_mu0.source_key not in relaxed_keys_after
        assert isinstance(
            phonon_source_candidate_by_key(doc, nudged_mu0.source_key),
            UnrelaxedTransitionStateSource,
        )
        assert mu0_job.id in doc.jobs
        assert any(
            isinstance(cand, UnrelaxedTransitionStateSource) and cand.key == nudged_mu0.source_key
            for cand in eligible_phonon_source_candidates(
                doc, include_unrelaxed_transition_states=True
            )
        )
        assert reconcile_stopping_sites(doc) == set()

    def test_promote_neb_peak_reads_transition_state_file_from_result_data(self, project) -> None:
        from pathlib import Path
        import shutil
        from uuid import UUID

        from mufinder.domain.models import Result
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        _service, doc, _host = project
        fixture_ts = Path(__file__).resolve().parents[1] / "fixtures" / "neb_path.ts"

        # 1. Absolute path under Result.data["transition_state_file"] (EnergyBarriersController key).
        abs_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.42, "transition_state_file": str(fixture_ts)},
        )
        doc.results[abs_result.id] = abs_result
        promoted_abs = promote_neb_peak_to_transition_state(doc, abs_result.id, label="ts_abs")
        assert promoted_abs.grouping.get("ts_origin") == "neb_peak"
        assert UUID(str(promoted_abs.grouping["seed_structure_id"])) in doc.structures

        # 2. Project-relative path under Result.data["transition_state_file"].
        rel_dir = doc.project_root / "files" / "energy_barriers_neb" / "neb_run"
        rel_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fixture_ts, rel_dir / "neb_path.ts")
        rel_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={
                "barrier_height_eV": 0.42,
                "transition_state_file": "files/energy_barriers_neb/neb_run/neb_path.ts",
            },
        )
        doc.results[rel_result.id] = rel_result
        promoted_rel = promote_neb_peak_to_transition_state(doc, rel_result.id, label="ts_rel")
        assert promoted_rel.grouping.get("ts_origin") == "neb_peak"
        assert UUID(str(promoted_rel.grouping["seed_structure_id"])) in doc.structures

        # 3. A path into the project's earlier folder, read through the result's own output.
        relative = rel_result.data["transition_state_file"]
        rel_result.output_files = [relative]
        rel_result.data["transition_state_file"] = "C:\\work\\" + relative.replace("/", "\\")
        promoted_moved = promote_neb_peak_to_transition_state(doc, rel_result.id, label="ts_moved")
        assert promoted_moved.grouping.get("ts_origin") == "neb_peak"
        (rel_dir / "neb_path.ts").unlink()
        with pytest.raises(ValueError, match="Could not find NEB band file"):
            promote_neb_peak_to_transition_state(doc, rel_result.id, label="ts_gone")
        assert reconcile_stopping_sites(doc) == set()

    def test_neb_set_definition_saddle_links_tracked_by_usage_retention_and_reclassification(
        self,
        project,
    ) -> None:
        from mufinder.domain.models import (
            SITE_KIND_STOPPING_SITE,
            CalculationDefinition,
        )
        from mufinder.services.stopping_sites import (
            STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON,
            create_transition_state_site,
            set_stopping_site_kind,
        )
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_SET_CALC_TYPE

        _service, doc, host = project
        ts_rec = create_transition_state_site(doc, (0.5, 0.25, 0.25), label="ts_neb_link")
        ts_site = doc.sites[ts_rec.representative_site_id]
        _complete_relaxation_for_site(doc, host, ts_site, energy=-99.5, muon_frac=(0.5, 0.25, 0.25))
        reconcile_stopping_sites(doc)

        # Store saddle link in a current NUDGED_ELASTIC_BAND_SET_CALC_TYPE definition (both row_settings and sources).
        neb_def = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
            parameters={
                "configuration": {
                    "sources": [
                        {
                            "key": "path_src",
                            "label": "A → B (src)",
                            "saddle_site_id": str(ts_rec.id),
                            "saddle_source_key": ts_rec.source_key,
                        }
                    ],
                    "row_settings": {
                        "path_rs": {
                            "saddle_site_id": str(ts_rec.id),
                            "saddle_source_key": ts_rec.source_key,
                        }
                    },
                }
            },
        )
        doc.calculations[neb_def.id] = neb_def

        # 1. site_usage finds both NEB-set saddle references.
        uses = site_usage(doc, doc.stopping_sites[ts_rec.id])
        assert {use.row_key for use in uses if use.kind is SiteUseKind.ENERGY_BARRIERS} == {
            "path_src",
            "path_rs",
        }

        # 2. Reclassifying TS -> stopping_site marks saddle_stale_reason on NEB-set row_settings & sources.
        outcome = set_stopping_site_kind(doc, ts_rec.id, SITE_KIND_STOPPING_SITE)
        assert outcome.changed is True
        config = neb_def.parameters["configuration"]
        assert (
            config["sources"][0]["saddle_stale_reason"]
            == STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON
        )
        assert (
            config["row_settings"]["path_rs"]["saddle_stale_reason"]
            == STALE_RECLASSIFIED_TO_STOPPING_SITE_REASON
        )

        # 3. Orphan retention keeps the TS record alive if its MuonSite is deleted while NEB-set references it.
        ts_orphan = create_transition_state_site(doc, (0.5, 0.5, 0.0), label="ts_orphan_keep")
        config["row_settings"]["path_orphan"] = {
            "saddle_site_id": str(ts_orphan.id),
            "saddle_source_key": ts_orphan.source_key,
        }
        doc.sites.pop(ts_orphan.representative_site_id)
        reconcile_stopping_sites(doc)
        assert ts_orphan.id in doc.stopping_sites
        assert doc.stopping_sites[ts_orphan.id].stale_reason != ""

    @pytest.mark.parametrize(
        "bad_matrix",
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 0]],  # singular (det == 0)
            [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],  # negative determinant (det == -1)
            [[2, 0], [0, 2]],  # wrong shape (2x2)
            [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]],  # non-integer float
            [[True, 0, 0], [0, 1, 0], [0, 0, 1]],  # boolean entry
        ],
        ids=["singular", "negative_det", "wrong_shape", "non_integer", "boolean"],
    )
    def test_create_transition_state_site_rejects_invalid_supercell_matrix(
        self, project, bad_matrix
    ) -> None:
        from mufinder.services.stopping_sites import create_transition_state_site

        _service, doc, _host = project
        sites_before = dict(doc.sites)
        stopping_before = dict(doc.stopping_sites)
        prov_before = len(doc.provenance)

        with pytest.raises(ValueError):
            create_transition_state_site(
                doc,
                (0.5, 0.25, 0.25),
                label="bad_sc_ts",
                supercell_matrix=bad_matrix,
            )

        assert doc.sites == sites_before
        assert doc.stopping_sites == stopping_before
        assert len(doc.provenance) == prov_before

    def test_transition_state_mutations_propagate_provenance_oserror_and_roll_back(
        self, project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pathlib import Path

        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, Result
        from mufinder.services import stopping_sites as stopping_sites_mod
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            nudge_transition_state_off_ridge,
            promote_neb_peak_to_transition_state,
            set_stopping_site_kind,
        )
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        service, doc, host = project
        eq_site = MuonSite(
            label="eq_rollback",
            source_structure_id=host.id,
            initial_fractional_position=[0.25, 0.25, 0.25],
        )
        doc.sites[eq_site.id] = eq_site
        _complete_relaxation_for_site(
            doc, host, eq_site, energy=-100.0, muon_frac=(0.25, 0.25, 0.25)
        )
        ts_existing = create_transition_state_site(doc, (0.5, 0.5, 0.5), label="ts_existing")
        fixture_ts = Path(__file__).resolve().parents[1] / "fixtures" / "neb_path.ts"
        neb_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.42, "transition_state_file": str(fixture_ts)},
        )
        doc.results[neb_result.id] = neb_result
        reconcile_stopping_sites(doc)
        service.save_project(doc)
        assert (doc.project_root / "project.json").is_file()

        eq_record = next(
            rec for rec in doc.stopping_sites.values() if rec.representative_site_id == eq_site.id
        )

        def _boom(_document, _record):
            raise OSError("disk full")

        monkeypatch.setattr(stopping_sites_mod, "append_provenance", _boom)

        sites_before = set(doc.sites)
        structs_before = set(doc.structures)
        stopping_before = set(doc.stopping_sites)
        prov_before = len(doc.provenance)

        # 1. create_transition_state_site rolls back on OSError.
        with pytest.raises(OSError, match="disk full"):
            create_transition_state_site(doc, (0.5, 0.25, 0.25), label="should_rollback")
        assert set(doc.sites) == sites_before
        assert set(doc.stopping_sites) == stopping_before
        assert len(doc.provenance) == prov_before

        # 2. promote_neb_peak_to_transition_state rolls back structure + site + stopping_site.
        with pytest.raises(OSError, match="disk full"):
            promote_neb_peak_to_transition_state(doc, neb_result.id, label="should_rollback_neb")
        assert set(doc.structures) == structs_before
        assert set(doc.sites) == sites_before
        assert set(doc.stopping_sites) == stopping_before
        assert len(doc.provenance) == prov_before

        # 3. nudge_transition_state_off_ridge (child & in-place) rolls back on OSError.
        orig_pos = list(doc.stopping_sites[ts_existing.id].fractional_position)
        with pytest.raises(OSError, match="disk full"):
            nudge_transition_state_off_ridge(
                doc,
                ts_existing.id,
                mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                hop_tangent_cartesian=[1.0, 0.0, 0.0],
                in_place=False,
            )
        assert set(doc.structures) == structs_before
        assert set(doc.sites) == sites_before

        with pytest.raises(OSError, match="disk full"):
            nudge_transition_state_off_ridge(
                doc,
                ts_existing.id,
                mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                hop_tangent_cartesian=[1.0, 0.0, 0.0],
                in_place=True,
            )
        assert set(doc.structures) == structs_before
        assert doc.stopping_sites[ts_existing.id].fractional_position == orig_pos

        # 4. set_stopping_site_kind rolls back on OSError.
        with pytest.raises(OSError, match="disk full"):
            set_stopping_site_kind(doc, eq_record.id, SITE_KIND_TRANSITION_STATE)
        assert (
            doc.stopping_sites[eq_record.id].origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        )
        assert len(doc.provenance) == prov_before

    def test_promote_neb_peak_resolves_muonium_charge_from_bound_neb_definition(
        self, project
    ) -> None:
        from pathlib import Path

        from mufinder.domain.charge_states import muon_relaxation_calc_type
        from mufinder.domain.models import CalculationDefinition, CalculationRun, Result
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import (
            NUDGED_ELASTIC_BAND_CALC_TYPE,
            NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        )

        _service, doc, _host = project
        fixture_ts = Path(__file__).resolve().parents[1] / "fixtures" / "neb_path.ts"

        # Case 1: NEB result has NO charge_state in Result.data, form state is empty,
        # link goes ONLY via run.result_id (result.calculation_run_id=None), and the
        # source snapshot lives ONLY on the NUDGED_ELASTIC_BAND_SET_CALC_TYPE definition!
        neb_job = Job(
            label="neb_mu0",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        doc.jobs[neb_job.id] = neb_job
        neb_result = Result(
            calculation_run_id=None,  # reverse-only link via run.result_id!
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.42, "transition_state_file": str(fixture_ts)},
        )
        neb_run = CalculationRun(
            job_id=neb_job.id,
            status=JobStatus.COMPLETED,
            result_id=neb_result.id,
        )
        doc.runs[neb_run.id] = neb_run
        doc.results[neb_result.id] = neb_result
        neb_def = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
            parameters={
                "job_ids_by_label": {"path_mu0": str(neb_job.id)},
                "configuration": {
                    "sources": [
                        {
                            "key": "path_mu0",
                            "charge_state": MUONIUM_CHARGE_STATE,
                        }
                    ]
                },
            },
        )
        doc.calculations[neb_def.id] = neb_def
        doc.ui_state.clear()

        promoted = promote_neb_peak_to_transition_state(doc, neb_result.id, label="ts_mu0_promoted")
        assert promoted.charge_state == MUONIUM_CHARGE_STATE

        # Case 2: Source snapshot omits charge_state, but reactant_job_id names a muonium relaxation job.
        reactant_mu0_job = Job(
            label="relax_mu0",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type(MUONIUM_CHARGE_STATE),
            status=JobStatus.COMPLETED,
        )
        doc.jobs[reactant_mu0_job.id] = reactant_mu0_job
        neb_def.parameters["configuration"]["sources"][0] = {
            "key": "path_mu0",
            "reactant_job_id": str(reactant_mu0_job.id),
        }
        promoted_from_job = promote_neb_peak_to_transition_state(
            doc, neb_result.id, label="ts_mu0_from_job"
        )
        assert promoted_from_job.charge_state == MUONIUM_CHARGE_STATE

    def test_provenance_failure_rolls_back_reconciliation_side_effects(
        self, project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pathlib import Path

        from mufinder.domain.models import Result
        from mufinder.services import stopping_sites as stopping_sites_mod
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            nudge_transition_state_off_ridge,
            promote_neb_peak_to_transition_state,
        )
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        service, doc, host = project
        low_a, _low_b, _high, ws_dict = two_site_project(doc, host)
        store_workspaces(doc, ws_dict)
        ws_id = next(iter(doc.analysis_workspaces))
        workspace = doc.analysis_workspaces[ws_id]
        # Put a remembered annotation on a grouped workspace (reconcile_stopping_sites clears it)
        # and a bogus summary pin pointing at a non-existent workspace (reconcile_stopping_sites drops it)!
        fake_annotation = [
            {
                "site_id": str(uuid4()),
                "name": "Pending Annotation",
                "name_is_custom": True,
                "notes": "Must survive rollback",
                "representative_job_id": str(relaxation_job_id(doc, low_a)),
                "member_job_ids": [str(relaxation_job_id(doc, low_a))],
                "fractional_position": [0.25, 0.25, 0.25],
            }
        ]
        bogus_pin = {
            POSITIVE_MUON_CHARGE_STATE: {
                "workspace_id": str(uuid4()),
                "workspace_name": "Stale Pin",
            }
        }
        ts_existing = create_transition_state_site(doc, (0.5, 0.5, 0.5), label="ts_reconcile_rb")
        fixture_ts = Path(__file__).resolve().parents[1] / "fixtures" / "neb_path.ts"
        neb_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.42, "transition_state_file": str(fixture_ts)},
        )
        doc.results[neb_result.id] = neb_result
        service.save_project(doc)

        # Inject reconciliation-owned state AFTER save (not yet reconciled).
        workspace.preserved_site_annotations = list(fake_annotation)
        doc.project.muon_sites_summary = dict(bogus_pin)

        def _boom(_document, _record):
            raise OSError("disk full")

        monkeypatch.setattr(stopping_sites_mod, "append_provenance", _boom)

        with pytest.raises(OSError, match="disk full"):
            create_transition_state_site(doc, (0.5, 0.25, 0.25), label="rb_create")
        assert doc.analysis_workspaces[ws_id].preserved_site_annotations == fake_annotation
        assert doc.project.muon_sites_summary == bogus_pin

        with pytest.raises(OSError, match="disk full"):
            promote_neb_peak_to_transition_state(doc, neb_result.id, label="rb_promote")
        assert doc.analysis_workspaces[ws_id].preserved_site_annotations == fake_annotation
        assert doc.project.muon_sites_summary == bogus_pin

        with pytest.raises(OSError, match="disk full"):
            nudge_transition_state_off_ridge(
                doc,
                ts_existing.id,
                mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                hop_tangent_cartesian=[1.0, 0.0, 0.0],
                in_place=True,
            )
        assert doc.analysis_workspaces[ws_id].preserved_site_annotations == fake_annotation
        assert doc.project.muon_sites_summary == bogus_pin

    def test_promote_and_nudge_supercell_fallback_maps_to_host_fractional_frame(
        self, project
    ) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.domain.models import Result, Structure
        from mufinder.services.stopping_sites import (
            nudge_transition_state_off_ridge,
            promote_neb_peak_to_transition_state,
        )
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        _service, doc, _old_host = project
        # Cubic host with a = 3.6 Å and a 2x1x1 supercell (a_super = 7.2 Å) with a mismatched host
        # atom count so host_frame_muon_fractional raises MuonDistortionError and hits the fallback.
        host = Structure(
            label="Cu_host",
            lattice_vectors=[[3.6, 0.0, 0.0], [0.0, 3.6, 0.0], [0.0, 0.0, 3.6]],
            species=["Cu"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        doc.structures[host.id] = host
        doc.project.host_structure_id = host.id

        sc_lat = ((7.2, 0.0, 0.0), (0.0, 3.6, 0.0), (0.0, 0.0, 3.6))

        def _sc_img(label: str, rc: float, energy: float, x_ang: float) -> TransitionStateImage:
            # Deliberately include only 1 Cu atom (instead of 2) so host_frame_muon_fractional falls back.
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=sc_lat,
                species=("Cu", "H:mu"),
                cartesian_positions=((0.0, 0.0, 0.0), (x_ang, 0.0, 0.0)),
                forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            )

        # Muon at x = 1.8 Å -> x_super = 0.25, x_host = 0.50!
        neb_images = [
            _sc_img("REA", 0.0, -100.0, 0.9),
            _sc_img("TST", 0.5, -99.5, 1.8),
            _sc_img("PRO", 1.0, -100.0, 2.7),
        ]
        neb_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.5, "image_energies_eV": [-100.0, -99.5, -100.0]},
        )
        doc.results[neb_result.id] = neb_result

        promoted = promote_neb_peak_to_transition_state(
            doc, neb_result, images=neb_images, label="ts_sc_fallback"
        )
        assert promoted.fractional_position == pytest.approx([0.5, 0.0, 0.0], abs=1e-5)
        site = doc.sites[promoted.representative_site_id]
        assert site.initial_fractional_position == pytest.approx([0.5, 0.0, 0.0], abs=1e-5)
        assert site.properties["transition_state"]["seed_site_fractional"] == pytest.approx(
            [0.5, 0.0, 0.0], abs=1e-5
        )

        # Nudge by +0.36 Å along y -> y_host = 0.10, while x stays at x_host = 0.50 (NOT x_super = 0.25)!
        nudged = nudge_transition_state_off_ridge(
            doc,
            promoted.id,
            mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            hop_tangent_cartesian=[1.0, 0.0, 0.0],
            step_ang=0.36,
            direction_sign=1,
            preferred_direction_cartesian=[0.0, 1.0, 0.0],
            in_place=False,
            label="ts_sc_nudged",
        )
        assert nudged.fractional_position == pytest.approx([0.5, 0.1, 0.0], abs=1e-5)
        assert np.allclose(
            doc.sites[nudged.representative_site_id].initial_fractional_position,
            [0.5, 0.1, 0.0],
            atol=1e-5,
        )

    def test_dual_charge_ts_stage_does_not_cross_contaminate(self, project) -> None:
        from mufinder.domain.models import (
            SITE_KIND_TRANSITION_STATE,
            CalculationDefinition,
            set_site_kind_for_charge,
        )
        from mufinder.services.stopping_sites import create_transition_state_site
        from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE

        _service, doc, host = project
        ts_pos = create_transition_state_site(
            doc, (0.5, 0.25, 0.25), charge_state=POSITIVE_MUON_CHARGE_STATE, label="dual_stage"
        )
        site = doc.sites[ts_pos.representative_site_id]
        set_site_kind_for_charge(site, MUONIUM_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        reconcile_stopping_sites(doc)

        # 1. Staging positive_muon via site.status="staged" + an unsubmitted relaxation row (job=None)
        #    must mark positive_muon "staged" while keeping muonium "unrelaxed"!
        site.status = "staged"
        relax_def = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
            input_structure_ids=[host.id],
            parameters={
                "configuration": {
                    "rows": [
                        {
                            "label": "dual_stage_pos",
                            "charge_state": POSITIVE_MUON_CHARGE_STATE,
                            "site_id": str(site.id),
                        }
                    ]
                }
            },
        )
        doc.calculations[relax_def.id] = relax_def
        reconcile_stopping_sites(doc)

        records_by_charge = {
            rec.charge_state: rec
            for rec in doc.stopping_sites.values()
            if rec.representative_site_id == site.id
        }
        assert records_by_charge[POSITIVE_MUON_CHARGE_STATE].grouping["ts_stage"] == "staged"
        assert records_by_charge[MUONIUM_CHARGE_STATE].grouping["ts_stage"] == "unrelaxed"

        # 2. Once positive_muon relaxes (site.status="relaxed") and muonium gains an unsubmitted
        #    relaxation row (job=None), positive_muon is "relaxed" and muonium is "staged"!
        _complete_relaxation_for_site(
            doc, host, site, charge_state=POSITIVE_MUON_CHARGE_STATE, energy=-99.5
        )
        relax_def.parameters["configuration"]["rows"].append(
            {
                "label": "dual_stage_mu0",
                "charge_state": MUONIUM_CHARGE_STATE,
                "site_id": str(site.id),
            }
        )
        reconcile_stopping_sites(doc)
        records_by_charge = {
            rec.charge_state: rec
            for rec in doc.stopping_sites.values()
            if rec.representative_site_id == site.id
        }
        assert records_by_charge[POSITIVE_MUON_CHARGE_STATE].grouping["ts_stage"] == "relaxed"
        assert records_by_charge[MUONIUM_CHARGE_STATE].grouping["ts_stage"] == "staged"


_UNGROUPING_ROUTES = ["clear grouping", "remove from analysis", "restart", "delete analysis"]


def _ungroup_by(route: str, document, workspace_id: str, job_ids) -> None:
    """Take the relaxations ``job_ids`` out of the grouping of analysis ``workspace_id``."""

    from mufinder.services.analysis_grouping import cleared_clustering_state
    from mufinder.services.analysis_workspaces import (
        delete_analysis_workspace,
        find_analysis_workspace,
        release_and_reconcile_relaxation_ids,
        remove_relaxations_from_workspace,
    )

    if route == "clear grouping":
        workspace = find_analysis_workspace(document, workspace_id)
        workspace["clustering"] = cleared_clustering_state(workspace["clustering"])
        store_workspaces(document, workspace)
    elif route == "remove from analysis":
        assert remove_relaxations_from_workspace(document, workspace_id, job_ids) is not None
    elif route == "restart":
        # Restarting the relaxations takes them out of their analyses; the sites stay,
        # stale, while rows use them, and are live again once the relaxations complete.
        for job_id in job_ids:
            document.jobs[job_id].status = JobStatus.DEFINED
        assert release_and_reconcile_relaxation_ids(document, job_ids)
        used = [r for r in document.stopping_sites.values() if r.representative_job_id in job_ids]
        assert {r.stale_reason for r in used} == {STALE_RELAXATION_REASON}
        for job_id in job_ids:
            document.jobs[job_id].status = JobStatus.COMPLETED
        reconcile_after_relaxation_change(document, [document.jobs[j] for j in job_ids])
    else:
        assert delete_analysis_workspace(document, workspace_id) is not None


def _left_as_main_left_it(document, workspace_id: str, records) -> None:
    """Put the ungrouped records of ``records`` in the state a cleared grouping saved by
    main leaves them: each a new record under a default name, its analysis remembering
    the custom name and notes under the old id, and rows naming the old id."""

    workspace = document.analysis_workspaces[UUID(workspace_id)]
    entries = []
    for old in records:
        current = document.stopping_sites.get(old.id)
        if current is None or current.origin_kind != STOPPING_SITE_SINGLE_RELAXATION_ORIGIN:
            continue
        del document.stopping_sites[old.id]
        fresh = replace(current, id=uuid4(), name="", name_is_custom=False, notes="")
        document.stopping_sites[fresh.id] = fresh
        if (old.name_is_custom or old.notes) and old.representative_job_id in workspace.job_ids:
            entries.append(
                {
                    "site_id": str(old.id),
                    "name": old.name,
                    "name_is_custom": old.name_is_custom,
                    "notes": old.notes,
                    "representative_job_id": str(old.representative_job_id),
                    "member_job_ids": [str(job) for job in old.member_job_ids],
                    "fractional_position": list(old.fractional_position),
                }
            )
    workspace.preserved_site_annotations = entries


_SIBLING_POSITIONS = {
    "J1": ((0.5, 0.25, 0.25), "4c"),
    "J2": ((0.25, 0.75, 0.25), "4d"),
    "J3": ((0.25, 0.25, 0.75), "4e"),
}


def _shared_relaxations_project(tmp_path: Path):
    """Analysis ``Cluster set`` groups J1 (custom name), J2 (notes) and J3 (plain), each
    with a Magnetic Fields row; returns the project, its job ids and a row-state reader."""

    from mufinder.domain.models import MagneticFieldRow
    from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
    from mufinder.services.project_service import ProjectService
    from tests.support.energy_barriers import grouped_siblings_project

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    jobs = {
        "J1": project.site.representative_job_id,
        "J2": project.custom.representative_job_id,
        "J3": project.noted.representative_job_id,
    }
    assert rename_stopping_site(document, project.site.id, "Ground custom")
    assert rename_stopping_site(document, project.custom.id, "")
    assert set_site_notes(document, project.custom.id, "notes on two")
    assert set_site_notes(document, project.noted.id, "")
    rows = {"MF2": project.field_row.id}
    for label, record in (("MF1", project.site), ("MF3", project.noted)):
        row = replace(
            document.magnetic_field_rows[project.field_row.id],
            id=uuid4(),
            label=label,
            stopping_site_id=record.id,
        )
        document.magnetic_field_rows[row.id] = row
        rows[label] = row.id
    assert isinstance(document.magnetic_field_rows[rows["MF1"]], MagneticFieldRow)

    def row_states(doc) -> dict[str, str]:
        return {
            label: str(
                magnetic_field_row_status_detail(doc, doc.magnetic_field_rows[row_id]).status
            )
            for label, row_id in sorted(rows.items())
        }

    return project, jobs, row_states


def _sibling_workspace(document, jobs, names, *, name: str = "Analysis") -> dict:
    """An analysis of the sibling relaxations ``names``, each its own cluster."""

    host = document.structures[document.project.host_structure_id]
    specs = [
        ClusterSpec(index, jobs[n], _SIBLING_POSITIONS[n][0], 0.1 * index, _SIBLING_POSITIONS[n][1])
        for index, n in enumerate(names, start=1)
    ]
    return clustered_workspace(host, specs, name=name)


def _grouping_of(document, jobs, names) -> dict:
    return _sibling_workspace(document, jobs, names)["clustering"]


def _set_grouping(document, workspace_id: str, clustering) -> None:
    """Store analysis ``workspace_id`` grouped by ``clustering``, or cleared when ``None``."""

    from mufinder.services.analysis_grouping import cleared_clustering_state
    from mufinder.services.analysis_workspaces import analysis_workspaces

    workspaces = analysis_workspaces(document)
    for workspace in workspaces:
        if workspace["id"] == workspace_id:
            workspace["clustering"] = (
                clustering
                if clustering is not None
                else cleared_clustering_state(workspace["clustering"])
            )
    store_workspaces(document, *workspaces)


def _add_analysis(document, jobs, name: str, names, *, grouped: bool = True) -> str:
    from mufinder.services.analysis_workspaces import analysis_workspaces

    workspace = _sibling_workspace(document, jobs, names, name=name)
    if not grouped:
        workspace["clustering"] = {}
    store_workspaces(document, *analysis_workspaces(document), workspace)
    return workspace["id"]


def _record_of(document, workspace_id: str, job):
    return next(
        r
        for r in document.stopping_sites.values()
        if str(r.workspace_id) == workspace_id
        and r.representative_job_id == job
        and not r.stale_reason
    )


def _attach_relaxation_output_claim(doc, site: MuonSite, output_file: str, created_at) -> UUID:
    job_id = relaxation_job_id(doc, site)
    job = doc.jobs[job_id]
    job.created_at = created_at
    job.submitted_at = None
    run = doc.runs[site.relaxation_run_id]
    assert run.result_id is not None
    doc.results[run.result_id].output_files = [output_file]
    return job_id


class TestStoppingSitesUngroupingAndOutputConflicts:
    @pytest.mark.parametrize("charge_state", [POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE])
    @pytest.mark.parametrize("route", _UNGROUPING_ROUTES)
    def test_a_site_record_follows_its_relaxation_out_of_a_grouping(
        self, tmp_path: Path, route: str, charge_state: str
    ) -> None:
        """Whichever way a relaxation leaves a grouping, its site stays the same record and
        every row on it (Magnetic Fields, Hyperfine Coupling, an Energy Barriers hop) stays
        attached with its status. The custom name and notes stay with the analysis."""

        from mufinder.services.project_service import ProjectService
        from tests.support.energy_barriers import grouped_siblings_project, sibling_state

        service = ProjectService()
        project = grouped_siblings_project(service, tmp_path, charge_state=charge_state)
        document = project.document
        ids = (project.site.id, project.custom.id, project.noted.id)
        jobs = [document.stopping_sites[record_id].representative_job_id for record_id in ids]

        _ungroup_by(route, document, project.workspace["id"], jobs)

        if route == "restart":
            # A site no row uses is not kept while its relaxation runs again.
            ids = (project.custom.id, project.noted.id)
        for record_id in ids:
            record = document.stopping_sites[record_id]
            assert (record.origin_kind, record.workspace_id, record.stale_reason) == (
                STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
                None,
                "",
            )
            assert record.charge_state == charge_state
        noted_key = document.stopping_sites[project.noted.id].source_key
        expected = {
            "custom": ("Sib two", False, ""),
            "noted": ("Sib three", False, ""),
            "field row": (project.custom.id, "ready"),
            "hyperfine": [(noted_key, "Sib three", "")],
            "hop": False,
        }
        assert sibling_state(document, project) == expected
        assert reconcile_stopping_sites(document) == set()

        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        assert reconcile_stopping_sites(reloaded) == set()
        assert sibling_state(reloaded, project) == expected
        assert {record_id for record_id in ids} <= set(reloaded.stopping_sites)

    @pytest.mark.parametrize("charge_state", [POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE])
    def test_re_applying_a_grouping_takes_back_each_relaxation_s_record(
        self, tmp_path: Path, charge_state: str
    ) -> None:
        """Re-applying a cleared grouping makes each cluster the record its representative
        relaxation had, a site without a custom name or notes included, and gives back the
        custom names and notes the analysis remembers. Every row stays attached."""

        from mufinder.services.analysis_workspaces import find_analysis_workspace
        from mufinder.services.project_service import ProjectService
        from tests.support.energy_barriers import grouped_siblings_project, sibling_state

        service = ProjectService()
        project = grouped_siblings_project(service, tmp_path, charge_state=charge_state)
        document = project.document
        before = sibling_state(document, project)
        grouping = find_analysis_workspace(document, project.workspace["id"])["clustering"]
        _ungroup_by("clear grouping", document, project.workspace["id"], [])
        service.save_project(document)
        document = service.load_project(document.project_root)

        workspace = find_analysis_workspace(document, project.workspace["id"])
        workspace["clustering"] = grouping
        store_workspaces(document, workspace)

        for record_id, cluster_index in (
            (project.site.id, 1),
            (project.custom.id, 2),
            (project.noted.id, 3),
        ):
            record = document.stopping_sites[record_id]
            assert (record.origin_kind, str(record.workspace_id), record.cluster_index) == (
                STOPPING_SITE_CLUSTER_ORIGIN,
                project.workspace["id"],
                cluster_index,
            )
        assert document.stopping_sites[project.site.id].name_is_custom is False
        assert sibling_state(document, project) == before
        assert reconcile_stopping_sites(document) == set()

        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        assert reconcile_stopping_sites(reloaded) == set()
        assert sibling_state(reloaded, project) == before

    @pytest.mark.parametrize("edit", ["notes", "name"])
    def test_re_applying_a_grouping_gives_back_each_remembered_field_the_site_lacks(
        self, project, edit: str
    ) -> None:
        """A name or notes given to a site while it was ungrouped stay, and the analysis gives
        back the other field it remembers."""

        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        assert set_site_notes(doc, first.id, "Remembered note")
        _ungroup_by("clear grouping", doc, workspace["id"], [])
        assert doc.stopping_sites[first.id].notes == ""

        if edit == "notes":
            assert set_site_notes(doc, first.id, "Added while ungrouped")
            expected = ("Ground state", True, "Added while ungrouped")
        else:
            assert rename_stopping_site(doc, first.id, "Renamed while ungrouped")
            expected = ("Renamed while ungrouped", True, "Remembered note")
        updated = find_analysis_workspace(doc, workspace["id"])
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )

        restored = doc.stopping_sites[first.id]
        assert restored.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
        assert (restored.name, restored.name_is_custom, restored.notes) == expected
        assert reconcile_stopping_sites(doc) == set()

    def test_a_failed_reconcile_leaves_the_names_and_notes_for_its_retry(
        self, project, monkeypatch
    ) -> None:
        """A reconcile that fails part way changes no record, so the retry still remembers
        the custom name and notes of the sites leaving the grouping."""

        from mufinder.services import stopping_sites as stopping_sites_mod
        from mufinder.services.analysis_workspaces import release_and_reconcile_relaxation_ids

        _service, doc, host = project
        low_a, _low_b, _high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        assert set_site_notes(doc, first.id, "Remembered note")

        original = stopping_sites_mod._uep_records
        calls = []

        def fail_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            return original(*args, **kwargs)

        monkeypatch.setattr(stopping_sites_mod, "_uep_records", fail_once)
        release_and_reconcile_relaxation_ids(doc, [relaxation_job_id(doc, low_a)])

        assert len(calls) >= 2
        (ws_entity,) = doc.analysis_workspaces.values()
        assert [
            (entry["site_id"], entry["name"], entry["notes"])
            for entry in ws_entity.preserved_site_annotations
        ] == [(str(first.id), "Ground state", "Remembered note")]

    def test_regrouping_onto_a_new_representative_keeps_no_extra_stale_site(self, project) -> None:
        """A remembered site that a nearby relaxation now represents is the cluster's record;
        a row on it by id needs no stale copy of its old key."""

        from mufinder.domain.models import MagneticFieldRow
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        row = MagneticFieldRow(
            label="Field row", host_structure_id=host.id, stopping_site_id=first.id
        )
        doc.magnetic_field_rows[row.id] = row
        _ungroup_by("clear grouping", doc, workspace["id"], [])

        updated = find_analysis_workspace(doc, workspace["id"])
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )

        restored = doc.stopping_sites[first.id]
        assert (restored.representative_job_id, restored.name) == (
            relaxation_job_id(doc, low_b),
            "Ground state",
        )
        assert [record.name for record in doc.stopping_sites.values() if record.stale_reason] == []
        assert reconcile_stopping_sites(doc) == set()

    def test_reclassifying_in_one_analysis_keeps_what_another_analysis_remembers(
        self, project
    ) -> None:
        """A relaxation another analysis remembers a name for, grouped here, is a sibling of
        the reclassified site; the other analysis still gives the name back when regrouped."""

        from mufinder.services.analysis_workspaces import (
            analysis_workspaces,
            find_analysis_workspace,
        )
        from mufinder.services.stopping_sites import set_stopping_site_kind

        _service, doc, host = project
        low_a, _low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Name in A")
        _ungroup_by("clear grouping", doc, workspace["id"], [])
        other = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
            name="B",
        )
        store_workspaces(doc, *analysis_workspaces(doc), other)
        (high_in_b,) = [
            r
            for r in _clusters(doc)
            if str(r.workspace_id) == other["id"]
            and r.representative_job_id == relaxation_job_id(doc, high)
        ]

        set_stopping_site_kind(doc, high_in_b.id, "transition_state")

        a_entity = doc.analysis_workspaces[first.workspace_id]
        assert [entry["name"] for entry in a_entity.preserved_site_annotations] == ["Name in A"]
        updated = find_analysis_workspace(doc, workspace["id"])
        _regroup(
            doc,
            updated,
            [ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c")],
        )
        (low_a_in_a,) = [
            r
            for r in _clusters(doc)
            if str(r.workspace_id) == workspace["id"]
            and r.representative_job_id == relaxation_job_id(doc, low_a)
        ]
        assert (low_a_in_a.name, low_a_in_a.name_is_custom) == ("Name in A", True)

    def test_a_row_on_the_old_key_keeps_a_stale_copy_when_a_record_moves(self, project) -> None:
        """A record that moves to a new representative leaves a stale copy for a row that
        uses its old key, and none for a row that names it by id."""

        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        old_key = first.source_key
        _use_in_hyperfine(doc, old_key)
        _ungroup_by("clear grouping", doc, workspace["id"], [])
        updated = find_analysis_workspace(doc, workspace["id"])
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )

        assert doc.stopping_sites[first.id].representative_job_id == relaxation_job_id(doc, low_b)
        assert [r.source_key for r in doc.stopping_sites.values() if r.stale_reason] == [old_key]
        assert reconcile_stopping_sites(doc) == set()

    def test_a_failed_regroup_changes_no_record(self, project, monkeypatch) -> None:
        """A regrouping whose reconcile fails part way leaves every record as it was; the next
        reconcile takes the records into the grouping with the remembered names."""

        from mufinder.services import stopping_sites as stopping_sites_mod

        _service, doc, host = project
        low_a, _low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        _ungroup_by("clear grouping", doc, workspace["id"], [])
        before = copy.deepcopy(doc.stopping_sites)

        regrouped = clustered_workspace(
            host,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        (ws_entity,) = doc.analysis_workspaces.values()
        ws_entity.clustering = regrouped["clustering"]

        def fail(*_args, **_kwargs):
            raise RuntimeError("boom")

        with monkeypatch.context() as patch:
            patch.setattr(stopping_sites_mod, "_uep_records", fail)
            with pytest.raises(RuntimeError, match="boom"):
                reconcile_stopping_sites(doc)
        assert doc.stopping_sites == before

        reconcile_stopping_sites(doc)
        restored = doc.stopping_sites[first.id]
        assert (restored.origin_kind, restored.name) == (
            STOPPING_SITE_CLUSTER_ORIGIN,
            "Ground state",
        )

    @pytest.mark.parametrize("charge_state", [POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE])
    @pytest.mark.parametrize("route", ["clear grouping", "remove from analysis", "reclassify"])
    def test_re_applying_a_grouping_saved_by_main_brings_its_rows_back(
        self, tmp_path: Path, route: str, charge_state: str
    ) -> None:
        """A project whose grouping main cleared remembers the old site ids that rows still
        name; re-applying the grouping brings those sites back under their ids, so the rows
        read ready again."""

        from mufinder.services.analysis_workspaces import find_analysis_workspace
        from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
        from mufinder.services.project_service import ProjectService
        from mufinder.services.stopping_sites import set_stopping_site_kind
        from tests.support.energy_barriers import grouped_siblings_project

        service = ProjectService()
        project = grouped_siblings_project(service, tmp_path, charge_state=charge_state)
        document = project.document
        workspace_id = project.workspace["id"]
        grouping = copy.deepcopy(find_analysis_workspace(document, workspace_id)["clustering"])
        records = [copy.deepcopy(r) for r in (project.site, project.custom, project.noted)]
        kept_jobs = None
        if route == "clear grouping":
            _ungroup_by(route, document, workspace_id, [])
        elif route == "remove from analysis":
            _ungroup_by(route, document, workspace_id, [project.noted.representative_job_id])
            kept_jobs = {project.site.representative_job_id, project.custom.representative_job_id}
        else:
            set_stopping_site_kind(document, project.site.id, "transition_state")
            kept_jobs = {project.custom.representative_job_id, project.noted.representative_job_id}
        _left_as_main_left_it(document, workspace_id, records)
        service.save_project(document)
        document = service.load_project(document.project_root)
        field_row = document.magnetic_field_rows[project.field_row.id]
        assert project.custom.id not in document.stopping_sites
        # Notes given to the custom sibling's relaxation while ungrouped stay with its site.
        (current,) = [
            r
            for r in document.stopping_sites.values()
            if r.representative_job_id == project.custom.representative_job_id
        ]
        assert set_site_notes(document, current.id, "noted while ungrouped")

        workspace = find_analysis_workspace(document, workspace_id)
        clustering = copy.deepcopy(grouping)
        if kept_jobs is not None:
            result = clustering["result"]
            result["clusters"] = [
                cluster
                for cluster in result["clusters"]
                if UUID(cluster["representative_job_id"]) in kept_jobs
            ]
            result.pop("cluster_labels", None)
        workspace["clustering"] = clustering
        store_workspaces(document, workspace)

        custom = document.stopping_sites[project.custom.id]
        assert (custom.origin_kind, custom.name, custom.name_is_custom, custom.notes) == (
            STOPPING_SITE_CLUSTER_ORIGIN,
            "Sibling custom",
            True,
            "noted while ungrouped",
        )
        assert field_row.stopping_site_id == custom.id
        assert str(magnetic_field_row_status_detail(document, field_row).status) == "ready"
        if route != "remove from analysis":
            # No row names the noted site's old id: its relaxation's record takes the notes.
            (noted,) = [
                r
                for r in document.stopping_sites.values()
                if r.representative_job_id == project.noted.representative_job_id
            ]
            assert (noted.origin_kind, noted.notes) == (
                STOPPING_SITE_CLUSTER_ORIGIN,
                "notes on sib three",
            )
        assert reconcile_stopping_sites(document) == set()

    def test_an_analysis_sharing_relaxations_with_an_ungrouped_one_detaches_no_more_rows_than_main(
        self,
        tmp_path: Path,
    ) -> None:
        """Grouping, naming and clearing a second analysis that holds the same relaxations
        leaves at least the rows main leaves attached (main: MF1 and MF2 ready, MF3 detached)."""

        from mufinder.services.project_service import ProjectService

        project, jobs, row_states = _shared_relaxations_project(tmp_path)
        document = project.document
        a = project.workspace["id"]
        a_grouping = _grouping_of(document, jobs, ["J1", "J2", "J3"])
        b_names = ["J1", "J2", "J3"]
        b = _add_analysis(document, jobs, "B", b_names, grouped=False)

        _set_grouping(document, a, None)
        _set_grouping(document, b, _grouping_of(document, jobs, b_names))
        assert rename_stopping_site(document, _record_of(document, b, jobs["J1"]).id, "B name")
        assert set_site_notes(document, _record_of(document, b, jobs["J2"]).id, "B notes")
        _set_grouping(document, a, copy.deepcopy(a_grouping))
        _set_grouping(document, b, None)
        _set_grouping(document, a, None)
        _set_grouping(document, b, _grouping_of(document, jobs, b_names))
        _set_grouping(document, a, copy.deepcopy(a_grouping))
        service = ProjectService()
        service.save_project(document)
        document = service.load_project(document.project_root)

        states = row_states(document)
        assert (states["MF1"], states["MF2"]) == ("ready", "ready")
        assert states["MF3"] == "ready"
        # Names and notes stay with the analysis that gave them.
        names = {
            (str(r.workspace_id), r.representative_job_id): (r.name, r.notes)
            for r in document.stopping_sites.values()
            if r.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN and not r.stale_reason
        }
        assert names[(a, jobs["J1"])][0] == "Ground custom"
        assert names[(a, jobs["J2"])][1] == "notes on two"
        assert names[(b, jobs["J1"])][0] == "B name"
        assert names[(b, jobs["J2"])][1] == "B notes"
        assert reconcile_stopping_sites(document) == set()

    def test_three_analyses_sharing_a_relaxation_detach_no_more_rows_than_main(
        self, tmp_path: Path
    ) -> None:
        """Clearing and re-applying three analyses that share J1, twice, leaves at least the
        rows main leaves attached (main: MF1 and MF2 ready, MF3 detached)."""

        from mufinder.services.project_service import ProjectService

        project, jobs, row_states = _shared_relaxations_project(tmp_path)
        document = project.document
        a = project.workspace["id"]
        groupings = {a: _grouping_of(document, jobs, ["J1", "J2", "J3"])}
        b = _add_analysis(document, jobs, "B", ["J1", "J2"])
        c = _add_analysis(document, jobs, "Cc", ["J1", "J3"])
        groupings[b] = _grouping_of(document, jobs, ["J1", "J2"])
        groupings[c] = _grouping_of(document, jobs, ["J1", "J3"])
        assert rename_stopping_site(document, _record_of(document, b, jobs["J1"]).id, "B J1")
        assert rename_stopping_site(document, _record_of(document, c, jobs["J1"]).id, "C J1")

        for _round in range(2):
            for workspace_id in (a, b, c):
                _set_grouping(document, workspace_id, None)
            for workspace_id in (c, a, b):
                _set_grouping(document, workspace_id, copy.deepcopy(groupings[workspace_id]))
        service = ProjectService()
        service.save_project(document)
        document = service.load_project(document.project_root)

        states = row_states(document)
        assert (states["MF1"], states["MF2"]) == ("ready", "ready")
        assert states["MF3"] == "ready"
        assert _record_of(document, a, jobs["J1"]).name == "Ground custom"
        assert _record_of(document, b, jobs["J1"]).name == "B J1"
        assert _record_of(document, c, jobs["J1"]).name == "C J1"
        assert reconcile_stopping_sites(document) == set()

    def test_a_name_and_notes_given_to_an_ungrouped_site_stay_when_an_analysis_groups_it(
        self,
        project,
    ) -> None:
        """The name belongs to the site: a custom name and notes given while the relaxation is
        ungrouped stay on its record when an analysis groups it."""

        _service, doc, host = project
        low_a, _low_b, high, workspace = two_site_project(doc, host)
        cleared = clustered_workspace(host, [ClusterSpec(1, relaxation_job_id(doc, low_a))])
        _ungroup_by("clear grouping", doc, workspace["id"], [])
        (single,) = [r for r in _singles(doc) if r.representative_site_id == low_a.id]
        assert rename_stopping_site(doc, single.id, "Named while ungrouped")
        assert set_site_notes(doc, single.id, "Noted while ungrouped")

        other = {**cleared, "name": "Later analysis"}
        from mufinder.services.analysis_workspaces import analysis_workspaces

        store_workspaces(doc, *analysis_workspaces(doc), other)

        grouped = doc.stopping_sites[single.id]
        assert (str(grouped.workspace_id), grouped.origin_kind) == (
            other["id"],
            STOPPING_SITE_CLUSTER_ORIGIN,
        )
        assert (grouped.name, grouped.name_is_custom, grouped.notes) == (
            "Named while ungrouped",
            True,
            "Noted while ungrouped",
        )

    def test_regrouping_onto_a_new_representative_keeps_what_it_was_given_while_ungrouped(
        self,
        project,
    ) -> None:
        """A cluster that a nearby relaxation now represents is that relaxation's record when
        rows name it, with the notes given to it while ungrouped and the name its analysis
        remembers."""

        from mufinder.domain.models import MagneticFieldRow
        from mufinder.services.analysis_workspaces import find_analysis_workspace

        _service, doc, host = project
        low_a, low_b, high, workspace = _bound_project(doc, host)
        store_workspaces(doc, workspace)
        first, _second = _clusters(doc)
        assert rename_stopping_site(doc, first.id, "Ground state")
        _ungroup_by("clear grouping", doc, workspace["id"], [])
        (low_b_record,) = [r for r in _singles(doc) if r.representative_site_id == low_b.id]
        assert set_site_notes(doc, low_b_record.id, "B notes")
        row = MagneticFieldRow(
            label="On B", host_structure_id=host.id, stopping_site_id=low_b_record.id
        )
        doc.magnetic_field_rows[row.id] = row

        updated = find_analysis_workspace(doc, workspace["id"])
        _regroup(
            doc,
            updated,
            [
                ClusterSpec(1, relaxation_job_id(doc, low_b), (0.26, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )

        restored = doc.stopping_sites[low_b_record.id]
        assert (restored.origin_kind, restored.name, restored.notes) == (
            STOPPING_SITE_CLUSTER_ORIGIN,
            "Ground state",
            "B notes",
        )
        assert reconcile_stopping_sites(doc) == set()

    @pytest.mark.parametrize(
        ("custom_name", "custom_notes"),
        [
            pytest.param("Custom muon site", "", id="custom-name-only"),
            pytest.param("", "Measured at 20 K", id="custom-notes-only"),
            pytest.param("Custom muon site", "Measured at 20 K", id="name-and-notes"),
        ],
    )
    def test_annotated_ungrouped_stopping_site_survives_output_conflict_and_recovers(
        self, project, custom_name: str, custom_notes: str
    ) -> None:
        from datetime import datetime, timezone

        from mufinder.domain.models import MagneticFieldRow
        from mufinder.services.stopping_sites import (
            STALE_OUTPUT_CONFLICT_REASON,
            keys_leaving_catalogue_for_rows,
            reconcile_after_magnetic_field_change,
            sites_leaving_catalogue_for_magnetic_rows,
        )

        service, doc, host = project
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        annotated = add_relaxed_muon_site(doc, label="annotated", total_energy=-100.0)
        plain = add_relaxed_muon_site(doc, label="plain", total_energy=-99.0)
        _attach_relaxation_output_claim(doc, annotated, "files/shared/annotated.castep", base)
        _attach_relaxation_output_claim(doc, plain, "files/shared/plain.castep", base)
        reconcile_stopping_sites(doc)

        annotated_record = next(
            r for r in _singles(doc) if r.representative_site_id == annotated.id
        )
        plain_record = next(r for r in _singles(doc) if r.representative_site_id == plain.id)
        if custom_name:
            assert rename_stopping_site(doc, annotated_record.id, custom_name)
        if custom_notes:
            assert set_site_notes(doc, annotated_record.id, custom_notes)
        expected_name = doc.stopping_sites[annotated_record.id].name
        expected_name_is_custom = doc.stopping_sites[annotated_record.id].name_is_custom

        # Add tied rivals so both relaxations lose output ownership; neither has downstream uses.
        rival_annotated = add_relaxed_muon_site(doc, label="rival_a", total_energy=-98.0)
        rival_plain = add_relaxed_muon_site(doc, label="rival_p", total_energy=-97.0)
        _attach_relaxation_output_claim(doc, rival_annotated, "files/shared/annotated.castep", base)
        _attach_relaxation_output_claim(doc, rival_plain, "files/shared/plain.castep", base)

        reconcile_stopping_sites(doc, prune_stale=True)
        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)

        # Annotated ungrouped site survives reload as stale; unannotated site is pruned.
        assert annotated_record.id in reloaded.stopping_sites
        assert plain_record.id not in reloaded.stopping_sites
        kept = reloaded.stopping_sites[annotated_record.id]
        assert kept.stale_reason == STALE_OUTPUT_CONFLICT_REASON
        assert kept.pinned is False
        assert (kept.name, kept.name_is_custom, kept.notes) == (
            expected_name,
            expected_name_is_custom,
            custom_notes,
        )
        assert eligible_quantum_source_candidates(reloaded) == []

        # Selection rejects the conflicted record with STALE_OUTPUT_CONFLICT_REASON.
        row = next(item for item in site_browser_rows(reloaded) if item.site_id == kept.id)
        assert (
            site_selection_reason(reloaded, row, SiteSelectionRequest("Select sites"))
            == STALE_OUTPUT_CONFLICT_REASON
        )
        assert (
            site_selection_reason(
                reloaded,
                row,
                SiteSelectionRequest(
                    "Select sites", reason=relaxed_site_selection_reason(reloaded)
                ),
            )
            == STALE_OUTPUT_CONFLICT_REASON
        )

        # Removing a Magnetic Fields or Hyperfine row on the annotated conflicted site keeps it.
        mf_row = MagneticFieldRow(
            label="Field on conflicted",
            host_structure_id=host.id,
            stopping_site_id=kept.id,
        )
        reloaded.magnetic_field_rows[mf_row.id] = mf_row
        assert sites_leaving_catalogue_for_magnetic_rows(reloaded, [mf_row.id]) == []
        del reloaded.magnetic_field_rows[mf_row.id]
        assert reconcile_after_magnetic_field_change(reloaded) is False
        assert kept.id in reloaded.stopping_sites

        hyperfine_def = _use_in_hyperfine(reloaded, kept.source_key)
        assert (
            keys_leaving_catalogue_for_rows(reloaded, [(hyperfine_def.id, kept.source_key)])
            == set()
        )
        del reloaded.calculations[hyperfine_def.id]

        # Clearing the conflict restores the exact same record live with its annotations intact.
        remove_relaxation_jobs(reloaded, rival_annotated)
        restored = reloaded.stopping_sites[annotated_record.id]
        assert restored.stale_reason == ""
        assert (restored.name, restored.name_is_custom, restored.notes) == (
            expected_name,
            expected_name_is_custom,
            custom_notes,
        )
        assert [cand.key for cand in eligible_quantum_source_candidates(reloaded)] == [
            str(annotated.id)
        ]

    def test_pinned_cluster_reports_output_conflict_and_stays_unresolved_after_reload(
        self, project
    ) -> None:
        from datetime import datetime, timezone

        from mufinder.services.muon_sites_summary import pinned_source_selection
        from mufinder.services.stopping_sites import (
            STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON,
            reconcile_after_magnetic_field_change,
        )
        from tests.support.muon_sites import pin_workspace

        service, doc, host = project
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        low = add_relaxed_muon_site(doc, label="low", total_energy=-100.0)
        high = add_relaxed_muon_site(doc, label="high", total_energy=-99.0)
        low_job = _attach_relaxation_output_claim(doc, low, "files/shared/low.castep", base)
        high_job = _attach_relaxation_output_claim(doc, high, "files/unique/high.castep", base)
        workspace = clustered_workspace(
            host,
            [
                ClusterSpec(1, low_job, (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, high_job, (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        pin_workspace(doc, workspace)

        rival = add_relaxed_muon_site(doc, label="rival", total_energy=-98.0)
        _attach_relaxation_output_claim(doc, rival, "files/shared/low.castep", base)
        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)

        low_cluster = next(r for r in _clusters(reloaded) if r.representative_job_id == low_job)
        assert low_cluster.stale_reason == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
        assert low_cluster.pinned is True
        assert reconcile_after_magnetic_field_change(reloaded) is False
        assert low_cluster.id in reloaded.stopping_sites

        row = next(item for item in site_browser_rows(reloaded) if item.site_id == low_cluster.id)
        assert (
            site_selection_reason(reloaded, row, SiteSelectionRequest("Select sites"))
            == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
        )

        selection = pinned_source_selection(reloaded)
        assert selection.keys() == [str(high.id)]
        assert [
            (site.cluster_index, site.representative_job_id) for site in selection.unresolved
        ] == [(1, low_job)]

    def test_conflicted_relaxed_transition_state_goes_stale_preserves_geometry_and_recovers(
        self,
        project,
    ) -> None:
        from datetime import datetime, timezone

        from mufinder.domain.models import (
            STOPPING_SITE_TRANSITION_STATE_ORIGIN,
            MagneticFieldRow,
        )
        from mufinder.services.energy_barrier_hops import resolve_energy_barrier_saddle_link
        from mufinder.services.source_candidates import eligible_phonon_source_candidates
        from mufinder.services.stopping_sites import (
            STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON,
            reconcile_after_magnetic_field_change,
            set_stopping_site_kind,
        )
        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        service, doc, host = project
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

        # Build a 2x2x2 supercell relaxed saddle site with distinct pre-relaxation guess vs relaxed position.
        eq = add_relaxed_muon_site(doc, label="eq", total_energy=-812.0)
        saddle = add_relaxed_muon_site(doc, label="saddle", total_energy=-811.2)
        saddle.source_structure_id = host.id
        saddle.initial_fractional_position = [0.13, 0.41, 0.27]
        saddle.relaxed_fractional_position = [0.25, 0.0, 0.0]
        saddle_run = doc.runs[saddle.relaxation_run_id]
        assert saddle_run.result_id is not None
        saddle_struct = doc.structures[doc.results[saddle_run.result_id].derived_structure_ids[0]]
        saddle_struct.lattice_vectors = [
            [2.0 * value for value in vector] for vector in host.lattice_vectors
        ]
        # 2x2x2 host copies of host.species (2 Si atoms -> 16 Si atoms) + H:mu at supercell (0.125, 0, 0) -> host (0.25, 0, 0).
        super_species: list[str] = []
        super_positions: list[list[float]] = []
        for ix in range(2):
            for iy in range(2):
                for iz in range(2):
                    for sp, pos in zip(host.species, host.fractional_positions, strict=True):
                        super_species.append(sp)
                        super_positions.append(
                            [(pos[0] + ix) / 2.0, (pos[1] + iy) / 2.0, (pos[2] + iz) / 2.0]
                        )
        super_species.append("H:mu")
        super_positions.append([0.125, 0.0, 0.0])
        saddle_struct.species = super_species
        saddle_struct.fractional_positions = super_positions
        saddle_struct.parent_structure_id = host.id

        saddle_job_id = _attach_relaxation_output_claim(
            doc, saddle, "files/shared/saddle.castep", base
        )
        _attach_relaxation_output_claim(doc, eq, "files/unique/eq.castep", base)
        bind_muon_relaxation_row(doc, saddle, doc.jobs[saddle_job_id], POSITIVE_MUON_CHARGE_STATE)
        reconcile_stopping_sites(doc)

        single = next(r for r in _singles(doc) if r.representative_site_id == saddle.id)
        assert rename_stopping_site(doc, single.id, "Bridge saddle")
        assert set_site_notes(doc, single.id, "1 imaginary mode")
        set_stopping_site_kind(doc, single.id, "transition_state")

        ts_record = doc.stopping_sites[single.id]
        assert ts_record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert ts_record.stale_reason == ""
        assert ts_record.fractional_position == pytest.approx([0.25, 0.0, 0.0])

        # Unsubmitted Quantum Corrections row, Energy Barriers saddle link, and Magnetic Fields row.
        qc_def = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={
                "configuration": {
                    "selected_sources": [ts_record.source_key],
                    "sources": [{"key": ts_record.source_key, "label": "Bridge saddle"}],
                },
                "phonon_job_ids_by_label": {},
            },
        )
        doc.calculations[qc_def.id] = qc_def
        hop_key = f"{eq.id}:{eq.id}:1"
        doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {
            "generated_sources": [
                {
                    "key": hop_key,
                    "saddle_site_id": str(ts_record.id),
                    "saddle_source_key": ts_record.source_key,
                }
            ]
        }
        mf_row = MagneticFieldRow(
            label="Field on TS",
            host_structure_id=host.id,
            stopping_site_id=ts_record.id,
        )
        doc.magnetic_field_rows[mf_row.id] = mf_row

        # Add a tied rival claiming the saddle's .castep output.
        rival = add_relaxed_muon_site(doc, label="rival", total_energy=-811.0)
        _attach_relaxation_output_claim(doc, rival, "files/shared/saddle.castep", base)
        reconcile_stopping_sites(doc, prune_stale=True)
        service.save_project(doc)
        reloaded = service.load_project(doc.project_root)

        # Record stays preserved and stale with its relaxed geometry & annotations intact.
        assert ts_record.id in reloaded.stopping_sites
        stale_ts = reloaded.stopping_sites[ts_record.id]
        assert stale_ts.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert stale_ts.stale_reason == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
        assert stale_ts.grouping["ts_stage"] == "relaxed"
        assert stale_ts.representative_job_id == saddle_job_id
        assert stale_ts.member_job_ids == []
        assert stale_ts.relative_energy_ev is None
        assert (stale_ts.name, stale_ts.name_is_custom, stale_ts.notes) == (
            "Bridge saddle",
            True,
            "1 imaginary mode",
        )
        assert stale_ts.fractional_position == pytest.approx([0.25, 0.0, 0.0])
        assert reconcile_stopping_sites(reloaded) == set()

        # Removing the Magnetic Fields row does not prune the stale transition-state record.
        del reloaded.magnetic_field_rows[mf_row.id]
        assert reconcile_after_magnetic_field_change(reloaded) is False
        assert ts_record.id in reloaded.stopping_sites

        # Picker blocks selection with STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON for both modes.
        row = next(item for item in site_browser_rows(reloaded) if item.site_id == stale_ts.id)
        for allow_unrelaxed in (False, True):
            assert (
                site_selection_reason(
                    reloaded,
                    row,
                    SiteSelectionRequest(
                        "Select TS",
                        reason=relaxed_site_selection_reason(
                            reloaded, include_unrelaxed_transition_states=allow_unrelaxed
                        ),
                        allow_unrelaxed=allow_unrelaxed,
                        accepted_kinds="transition_states",
                    ),
                )
                == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON
            )

        # Unsubmitted Quantum Corrections row is marked stale with no candidate.
        qc_candidates = eligible_phonon_source_candidates(
            reloaded, include_unrelaxed_transition_states=True
        )
        assert all(cand.key != stale_ts.source_key for cand in qc_candidates)
        (qc_row,) = relaxed_site_rows(reloaded, reloaded.calculations[qc_def.id], qc_candidates)
        assert qc_row.candidate is None
        assert qc_row.stale_reason == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON

        # Energy Barriers saddle link resolves as stale.
        linked_rec, linked_cand, link_reason = resolve_energy_barrier_saddle_link(
            reloaded, None, [], hop_key
        )
        assert linked_rec is stale_ts
        assert linked_cand is None
        assert link_reason == STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON

        # Clearing the conflict restores the exact same record live with geometry & annotations intact.
        remove_relaxation_jobs(reloaded, rival)
        recovered = reloaded.stopping_sites[ts_record.id]
        assert recovered.stale_reason == ""
        assert recovered.member_job_ids == [saddle_job_id]
        assert (recovered.name, recovered.name_is_custom, recovered.notes) == (
            "Bridge saddle",
            True,
            "1 imaginary mode",
        )
        assert recovered.fractional_position == pytest.approx([0.25, 0.0, 0.0])
        linked_rec, linked_cand, link_reason = resolve_energy_barrier_saddle_link(
            reloaded, None, [], hop_key
        )
        assert linked_rec is recovered
        assert linked_cand is not None
        assert link_reason == ""
