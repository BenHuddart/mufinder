"""Behaviour tests for the stored relaxation analysis workspaces and their summary pins."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import STOPPING_SITE_CLUSTER_ORIGIN, CalculationDefinition
from mufinder.persistence.json_store import ProjectStore
from mufinder.services.analysis_grouping import DEFAULT_GROUPING_SETTINGS
from mufinder.services.analysis_workspaces import (
    RELAXATION_ANALYSIS_VIEW_STATES_KEY,
    WORKSPACE_SCHEMA_VERSION,
    PinRefusal,
    add_analysis_workspace,
    analysis_workspace_count,
    analysis_workspace_labels,
    analysis_workspaces,
    apply_grouping_confirmation,
    default_workspace_state,
    delete_analysis_workspace,
    find_analysis_workspace,
    has_analysis_workspaces,
    pin_analysis_workspace,
    pinned_charge_states,
    record_grouping_applied,
    relaxation_removal_note,
    remove_relaxations_from_workspace,
    set_analysis_workspaces,
    validate_pin_analysis_workspace,
    workspace_host,
    workspace_name,
)
from mufinder.services.muon_sites_summary import (
    muon_sites_summary_snapshots,
    unpin_muon_sites,
    workspace_job_ids,
)
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.project_service import ProjectService
from mufinder.services.source_candidates import (
    SELECTED_SOURCES_KEY,
    eligible_quantum_source_candidates,
)
from mufinder.services.stopping_sites import (
    STALE_RELAXATION_REASON,
    rename_stopping_site,
    set_site_notes,
    stopping_sites,
)
from tests.support.muon_sites import (
    MUONIUM_RELAXATION_CALC_TYPE,
    ClusterSpec,
    add_relaxed_muon_site,
    clustered_workspace,
    host_project,
    relaxation_job_id,
    remove_relaxation_jobs,
    store_workspaces,
    two_site_project,
)
from tests.support.structures import host_structure


@pytest.fixture
def project(tmp_path: Path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "workspaces.mufinder", "Workspaces")
    host = host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    return service, doc, host


def _workspace(host, *, charge_state: str = POSITIVE_MUON_CHARGE_STATE, name: str = "Analysis"):
    return clustered_workspace(
        host,
        [ClusterSpec(1, uuid4(), (0.25, 0.25, 0.25), 0.0, "8c")],
        charge_state=charge_state,
        name=name,
    )


# --- the stored list --------------------------------------------------------------


def test_reading_returns_copies_and_storing_skips_entries_that_are_not_workspaces(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    set_analysis_workspaces(doc, [workspace, "junk", 3])  # type: ignore[list-item]

    (read,) = analysis_workspaces(doc)
    read["name"] = "Changed"
    read["clustering"]["result"]["clusters"].clear()

    (again,) = analysis_workspaces(doc)
    assert again["name"] == "Analysis"
    assert len(again["clustering"]["result"]["clusters"]) == 1
    assert analysis_workspaces(None) == []


def test_storing_copies_each_workspace_and_splits_view_state(project) -> None:
    _service, doc, host = project
    workspace = {
        **_workspace(host),
        "show_shifted_positions": True,
        "viewer_state": {"zoom": 1.5},
        "displacement_state": {"mode": "abs"},
    }

    set_analysis_workspaces(doc, [workspace])
    workspace["name"] = "Changed"

    (stored_entity,) = doc.analysis_workspaces.values()
    assert stored_entity.name == "Analysis"
    assert "relaxation_analysis_workspaces" not in doc.ui_state
    assert doc.ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY][str(stored_entity.id)] == {
        "show_shifted_positions": True,
        "viewer_state": {"zoom": 1.5},
        "displacement_state": {"mode": "abs"},
    }
    (read,) = analysis_workspaces(doc)
    assert read["show_shifted_positions"] is True
    assert read["viewer_state"] == {"zoom": 1.5}
    assert read["displacement_state"] == {"mode": "abs"}
    set_analysis_workspaces(None, [workspace])  # no project: nothing to store


def test_deleting_removes_durable_entity_and_its_view_state(project) -> None:
    _service, doc, host = project
    first = {**_workspace(host, name="First"), "show_shifted_positions": True}
    second = {**_workspace(host, name="Second"), "viewer_state": {"zoom": 2.0}}
    set_analysis_workspaces(doc, [first, second])

    assert delete_analysis_workspace(doc, first["id"]) == []
    assert [str(ws_id) for ws_id in doc.analysis_workspaces] == [second["id"]]
    assert set(doc.ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY]) == {second["id"]}

    assert delete_analysis_workspace(doc, second["id"]) == []
    assert doc.analysis_workspaces == {}
    assert RELAXATION_ANALYSIS_VIEW_STATES_KEY not in doc.ui_state


def test_finding_a_workspace_by_id(project) -> None:
    _service, doc, host = project
    first, second = _workspace(host, name="First"), _workspace(host, name="Second")
    store_workspaces(doc, first, second)

    assert find_analysis_workspace(doc, second["id"])["name"] == "Second"
    assert find_analysis_workspace(doc, "missing") is None
    assert find_analysis_workspace(None, first["id"]) is None


def test_adding_a_workspace_records_it_in_the_journal(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host, name="Sites")

    add_analysis_workspace(doc, workspace)

    assert [w["id"] for w in analysis_workspaces(doc)] == [workspace["id"]]
    record = doc.provenance[-1]
    assert record.action == "create_analysis_workspace"
    assert record.parameters["workspace_id"] == workspace["id"]
    assert record.parameters["workspace_name"] == "Sites"


def test_a_workspace_whose_record_cannot_be_written_is_kept_and_saved(
    project, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    service, doc, host = project
    workspace = _workspace(host, name="Sites")
    records_before = list(doc.provenance)

    def refuse(_store, _payload) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ProjectStore, "append_provenance", refuse)

    with caplog.at_level("ERROR"):
        assert add_analysis_workspace(doc, workspace) is False

    assert [w["id"] for w in analysis_workspaces(doc)] == [workspace["id"]]
    assert doc.provenance == records_before
    assert "disk full" in caplog.text
    # The workspace is a project edit like any other: the next save keeps it.
    monkeypatch.undo()
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)
    assert [w["id"] for w in analysis_workspaces(reloaded)] == [workspace["id"]]
    assert [record.action for record in reloaded.provenance] == [
        record.action for record in records_before
    ]


def test_adding_a_workspace_says_its_record_was_written(project) -> None:
    _service, doc, host = project

    assert add_analysis_workspace(doc, _workspace(host)) is True


def test_the_workspace_host_is_the_structure_it_was_made_for(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)

    assert workspace_host(doc, workspace) is host
    assert workspace_host(None, workspace) is None
    assert workspace_host(doc, {**workspace, "host_structure_id": "not an id"}) is None
    assert workspace_host(doc, {**workspace, "host_structure_id": str(uuid4())}) is None


def test_workspace_job_ids_skip_values_that_are_not_ids() -> None:
    job_id = uuid4()

    assert workspace_job_ids({"job_ids": [str(job_id), "junk", None]}) == [job_id]
    assert workspace_job_ids({"job_ids": str(job_id)}) == []
    assert workspace_job_ids({}) == []


# --- deleting ---------------------------------------------------------------------


def test_deleting_removes_only_that_workspace_and_its_pin(project) -> None:
    _service, doc, host = project
    stale = _workspace(host, name="Preliminary")
    other = _workspace(host, charge_state=MUONIUM_CHARGE_STATE, name="Muonium")
    store_workspaces(doc, stale, other)
    assert pin_analysis_workspace(doc, stale["id"]).charge_state == POSITIVE_MUON_CHARGE_STATE
    assert pin_analysis_workspace(doc, other["id"]).charge_state == MUONIUM_CHARGE_STATE
    assert pinned_charge_states(doc, stale["id"]) == [POSITIVE_MUON_CHARGE_STATE]

    unpinned = delete_analysis_workspace(doc, stale["id"])

    assert unpinned == [POSITIVE_MUON_CHARGE_STATE]
    assert [w["id"] for w in analysis_workspaces(doc)] == [other["id"]]
    assert list(muon_sites_summary_snapshots(doc)) == [MUONIUM_CHARGE_STATE]


def test_deleting_an_unpinned_workspace_unpins_nothing(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    store_workspaces(doc, workspace)

    assert delete_analysis_workspace(doc, workspace["id"]) == []
    assert analysis_workspaces(doc) == []


def test_deleting_an_unknown_workspace_changes_nothing(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    store_workspaces(doc, workspace)

    assert delete_analysis_workspace(doc, "missing") is None
    assert [w["id"] for w in analysis_workspaces(doc)] == [workspace["id"]]


# --- grouping ---------------------------------------------------------------------


def test_recording_a_grouping_adds_one_finding_a_day(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    store_workspaces(doc, workspace)

    assert record_grouping_applied(doc, workspace["id"])
    count = len(doc.provenance)
    assert doc.provenance[-1].action == "sites_grouped"

    # A repeat is still reported, so the caller saves it, but adds no record.
    assert record_grouping_applied(doc, workspace["id"])
    assert len(doc.provenance) == count


def test_a_workspace_without_a_grouping_records_nothing(project) -> None:
    _service, doc, host = project
    workspace = {**_workspace(host), "clustering": {"result": None}}
    store_workspaces(doc, workspace)

    assert not record_grouping_applied(doc, workspace["id"])
    assert not record_grouping_applied(doc, "missing")
    assert doc.provenance == []


# --- pinning ----------------------------------------------------------------------


def test_pinning_stores_the_snapshot_under_its_charge_state(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    store_workspaces(doc, workspace)

    result = pin_analysis_workspace(doc, workspace["id"])

    assert result.charge_state == POSITIVE_MUON_CHARGE_STATE
    assert result.refusal is None
    stored = doc.project.muon_sites_summary[POSITIVE_MUON_CHARGE_STATE]
    assert stored["workspace_id"] == workspace["id"]
    assert stored["host_structure_id"] == str(host.id)


def test_applying_a_grouping_asks_first_only_for_a_pinned_analysis(project) -> None:
    _service, doc, host = project
    pinned = _workspace(host, charge_state=MUONIUM_CHARGE_STATE, name="Mu sites")
    unpinned = _workspace(host, name="Other")
    store_workspaces(doc, pinned, unpinned)
    pin_analysis_workspace(doc, pinned["id"])

    question = apply_grouping_confirmation(doc, pinned["id"])

    assert question is not None
    assert question.title == "Apply grouping"
    assert question.text == "Apply this grouping to 'Mu sites'?"
    assert question.detail == (
        "Its muonium sites are pinned to the Muon Sites summary. The summary and the "
        "workflows that list pinned sites will change to the new grouping."
    )
    assert question.accept_label == "Apply grouping"
    assert apply_grouping_confirmation(doc, unpinned["id"]) is None
    assert apply_grouping_confirmation(doc, str(uuid4())) is None


def test_pinning_an_unknown_workspace_returns_none(project) -> None:
    _service, doc, _host = project

    assert pin_analysis_workspace(doc, "missing") is None


def test_pinning_an_unclustered_workspace_is_refused(project) -> None:
    _service, doc, host = project
    workspace = {**_workspace(host), "clustering": {"result": None}}
    store_workspaces(doc, workspace)

    assert pin_analysis_workspace(doc, workspace["id"]).refusal is PinRefusal.NOT_CLUSTERED
    assert muon_sites_summary_snapshots(doc) == {}


def test_pinning_a_workspace_of_another_host_is_refused(project) -> None:
    service, doc, _host = project
    other_host = host_structure()
    service.add_structure(doc, other_host)
    workspace = _workspace(other_host)
    store_workspaces(doc, workspace)

    assert pin_analysis_workspace(doc, workspace["id"]).refusal is PinRefusal.OTHER_HOST
    assert muon_sites_summary_snapshots(doc) == {}


def test_pinning_a_charge_state_without_a_panel_is_refused(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host, charge_state="neutral")
    store_workspaces(doc, workspace)

    result = pin_analysis_workspace(doc, workspace["id"])

    assert result.refusal is PinRefusal.UNSUPPORTED_CHARGE_STATE
    assert muon_sites_summary_snapshots(doc) == {}


def test_unpinning_reports_whether_there_was_a_pin(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    store_workspaces(doc, workspace)
    pin_analysis_workspace(doc, workspace["id"])

    assert unpin_muon_sites(doc, POSITIVE_MUON_CHARGE_STATE)
    assert muon_sites_summary_snapshots(doc) == {}
    assert not unpin_muon_sites(doc, POSITIVE_MUON_CHARGE_STATE)


def test_default_workspace_state_builds_schema_versioned_payload() -> None:
    host_id = uuid4()
    job_ids = [uuid4(), uuid4()]

    workspace = default_workspace_state(
        name="  ",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        host_structure_id=host_id,
        job_ids=job_ids,
    )

    assert workspace["schema_version"] == WORKSPACE_SCHEMA_VERSION
    assert workspace["name"] == "Relaxation analysis"
    assert workspace_name(workspace) == "Relaxation analysis"
    assert workspace_name({"name": "  Positive muon  "}) == "Positive muon"
    assert workspace["charge_state"] == POSITIVE_MUON_CHARGE_STATE
    assert workspace["host_structure_id"] == str(host_id)
    assert workspace["job_ids"] == [str(job_id) for job_id in job_ids]
    assert workspace["show_shifted_positions"] is False
    assert workspace["clustering"] == {
        **DEFAULT_GROUPING_SETTINGS,
        "tolerance_scan": [],
        "result": None,
    }
    assert workspace["viewer_state"] == {}
    assert workspace["displacement_state"] == {}


def test_tab_order_and_view_state_survive_save_and_reload_without_rewriting_created_at(
    project,
) -> None:
    service, doc, host = project
    first = {**_workspace(host, name="Second tab"), "show_shifted_positions": True}
    second = {**_workspace(host, name="First tab"), "viewer_state": {"zoom": 2.0}}
    set_analysis_workspaces(doc, [first, second])
    created_before = {ws.id: ws.created_at for ws in doc.analysis_workspaces.values()}

    # Reorder and toggle view state; created_at stays stable while position updates.
    second["displacement_state"] = {"mode": "xyz"}
    set_analysis_workspaces(doc, [second, first])
    assert {ws.id: ws.created_at for ws in doc.analysis_workspaces.values()} == created_before
    service.save_project(doc)

    reloaded = service.load_project(doc.project_root)
    restored = analysis_workspaces(reloaded)
    assert [(ws["id"], ws["name"]) for ws in restored] == [
        (second["id"], "First tab"),
        (first["id"], "Second tab"),
    ]
    assert restored[0]["viewer_state"] == {"zoom": 2.0}
    assert restored[0]["displacement_state"] == {"mode": "xyz"}
    assert restored[1]["show_shifted_positions"] is True


def test_absent_charge_state_defaults_to_positive_muon(project) -> None:
    _service, doc, host = project
    ws_id = str(uuid4())
    set_analysis_workspaces(
        doc, [{"id": ws_id, "name": "No charge", "host_structure_id": str(host.id)}]
    )

    (stored,) = doc.analysis_workspaces.values()
    assert stored.charge_state == POSITIVE_MUON_CHARGE_STATE
    assert analysis_workspaces(doc)[0]["charge_state"] == POSITIVE_MUON_CHARGE_STATE


def test_add_analysis_workspace_resolves_ids_before_journal_and_rejects_blank(project) -> None:
    from mufinder.persistence.migrations import workspace_uuid_from_raw

    _service, doc, host = project
    with pytest.raises(ValueError, match="non-empty"):
        add_analysis_workspace(doc, {"id": "   ", "name": "Blank"})
    assert doc.analysis_workspaces == {}
    assert doc.provenance == []

    # Non-UUID string resolves deterministically before both entity creation and provenance.
    assert add_analysis_workspace(
        doc, {"id": "custom-ws", "name": "Custom", "host_structure_id": str(host.id)}
    )
    expected_id = str(workspace_uuid_from_raw("custom-ws"))
    assert [ws["id"] for ws in analysis_workspaces(doc)] == [expected_id]
    assert doc.provenance[-1].parameters["workspace_id"] == expected_id
    assert doc.provenance[-1].parameters["charge_state"] == POSITIVE_MUON_CHARGE_STATE

    # Omitted id mints one UUID shared by entity and Journal record.
    assert add_analysis_workspace(doc, {"name": "Minted", "host_structure_id": str(host.id)})
    minted_id = analysis_workspaces(doc)[-1]["id"]
    assert doc.provenance[-1].parameters["workspace_id"] == minted_id


def test_has_analysis_workspaces_and_count_avoid_copying_workspaces(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy as copy_module

    _service, doc, host = project
    assert not has_analysis_workspaces(None)
    assert analysis_workspace_count(None) == 0
    assert not has_analysis_workspaces(doc)
    assert analysis_workspace_count(doc) == 0

    set_analysis_workspaces(doc, [_workspace(host), _workspace(host, name="Second")])

    def forbid_deepcopy(*_args, **_kwargs):
        raise AssertionError("deepcopy must not be called for presence/count checks")

    monkeypatch.setattr(copy_module, "deepcopy", forbid_deepcopy)
    assert has_analysis_workspaces(doc) is True
    assert analysis_workspace_count(doc) == 2
    assert [label for _ws_id, label in analysis_workspace_labels(doc)] == ["Analysis", "Second"]
    assert analysis_workspace_labels(None) == []


def test_removing_relaxations_clears_grouping_preserves_settings_and_unpins(project) -> None:
    service, doc, host = project
    job_a, job_b = uuid4(), uuid4()
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(1, job_a, (0.25, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, job_b, (0.5, 0.0, 0.0), 0.2, "6b"),
        ],
        name="Grouped",
    )
    workspace["clustering"].update(
        {
            "method": "hier",
            "hierarchical_t": 0.42,
            "wyckoff_match_tolerance_ang": 0.18,
            "tolerance_scan": [[0.1, 2], [0.25, 2]],
        }
    )
    muonium = _workspace(host, charge_state=MUONIUM_CHARGE_STATE, name="Muonium")
    store_workspaces(doc, workspace, muonium)
    assert pin_analysis_workspace(doc, workspace["id"]).charge_state == POSITIVE_MUON_CHARGE_STATE
    assert pin_analysis_workspace(doc, muonium["id"]).charge_state == MUONIUM_CHARGE_STATE

    result = remove_relaxations_from_workspace(doc, workspace["id"], [job_a])

    assert result is not None
    assert result.removed_job_ids == (job_a,)
    assert result.remaining_job_count == 1
    assert result.grouping_cleared is True
    assert result.unpinned_charge_states == (POSITIVE_MUON_CHARGE_STATE,)
    updated = find_analysis_workspace(doc, workspace["id"])
    assert updated is not None
    assert updated["job_ids"] == [str(job_b)]
    assert updated["clustering"]["result"] is None
    assert updated["clustering"]["tolerance_scan"] == []
    assert "grouping" not in updated["clustering"]
    assert updated["clustering"]["method"] == "hier"
    assert updated["clustering"]["hierarchical_t"] == pytest.approx(0.42)
    assert updated["clustering"]["wyckoff_match_tolerance_ang"] == pytest.approx(0.18)
    assert list(muon_sites_summary_snapshots(doc)) == [MUONIUM_CHARGE_STATE]

    # Persists cleanly across save and reload.
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)
    reloaded_ws = find_analysis_workspace(reloaded, workspace["id"])
    assert reloaded_ws is not None
    assert reloaded_ws["job_ids"] == [str(job_b)]
    assert reloaded_ws["clustering"]["method"] == "hier"
    assert list(muon_sites_summary_snapshots(reloaded)) == [MUONIUM_CHARGE_STATE]


def test_removing_all_relaxations_and_noop_cases(project) -> None:
    _service, doc, host = project
    job_a = uuid4()
    workspace = default_workspace_state(
        name="Ungrouped",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        host_structure_id=host.id,
        job_ids=[job_a],
    )
    store_workspaces(doc, workspace)

    assert remove_relaxations_from_workspace(doc, "missing", [job_a]) is None
    noop = remove_relaxations_from_workspace(doc, workspace["id"], [uuid4()])
    assert noop is not None
    assert noop.removed_job_ids == ()
    assert noop.remaining_job_count == 1

    emptied = remove_relaxations_from_workspace(doc, workspace["id"], [job_a])
    assert emptied is not None
    assert emptied.removed_job_ids == (job_a,)
    assert emptied.remaining_job_count == 0
    assert emptied.grouping_cleared is False
    assert emptied.unpinned_charge_states == ()
    assert find_analysis_workspace(doc, workspace["id"])["job_ids"] == []


def test_validate_pin_checks_without_storing_snapshot(project) -> None:
    _service, doc, host = project
    workspace = _workspace(host)
    store_workspaces(doc, workspace)

    checked = validate_pin_analysis_workspace(doc, workspace["id"])
    assert checked is not None
    assert checked.charge_state == POSITIVE_MUON_CHARGE_STATE
    assert checked.refusal is None
    assert muon_sites_summary_snapshots(doc) == {}
    assert validate_pin_analysis_workspace(doc, "missing") is None


# --- relaxation jobs that leave the project ----------------------------------------


def _muonium_project(doc, host):
    """Two muonium relaxations grouped into two clusters in a muonium analysis."""

    mu_low = add_relaxed_muon_site(
        doc, label="mu_low", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE, total_energy=-90.0
    )
    mu_high = add_relaxed_muon_site(
        doc, label="mu_high", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE, total_energy=-89.5
    )
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(1, relaxation_job_id(doc, mu_low), (0.25, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, relaxation_job_id(doc, mu_high), (0.5, 0.0, 0.0), 0.5, "4b"),
        ],
        charge_state=MUONIUM_CHARGE_STATE,
        name="Muonium analysis",
    )
    return mu_low, mu_high, workspace


def _cluster_records(doc, workspace_id):
    return [
        record
        for record in stopping_sites(doc)
        if record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
        and str(record.workspace_id) == str(workspace_id)
    ]


def test_removing_a_member_relaxation_job_clears_its_grouping_pin_and_site_records(
    project,
) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    workspace["clustering"].update({"method": "hier", "hierarchical_t": 0.42})
    store_workspaces(doc, workspace)
    assert pin_analysis_workspace(doc, workspace["id"]).charge_state == POSITIVE_MUON_CHARGE_STATE
    assert len(_cluster_records(doc, workspace["id"])) == 2

    remove_relaxation_jobs(doc, high)

    updated = find_analysis_workspace(doc, workspace["id"])
    assert updated is not None
    # As 'Remove from analysis' leaves it: the job gone, the grouping cleared, the settings kept.
    assert updated["job_ids"] == [str(relaxation_job_id(doc, low_a))]
    assert updated["clustering"]["result"] is None
    assert updated["clustering"]["tolerance_scan"] == []
    assert updated["clustering"]["method"] == "hier"
    assert updated["clustering"]["hierarchical_t"] == pytest.approx(0.42)
    assert muon_sites_summary_snapshots(doc) == {}
    # The records agree at once: no cluster and no pin, one record per relaxation left.
    assert _cluster_records(doc, workspace["id"]) == []
    assert not any(record.pinned for record in stopping_sites(doc))
    assert {record.representative_job_id for record in stopping_sites(doc)} == {
        relaxation_job_id(doc, low_a),
        relaxation_job_id(doc, low_b),
    }


def test_removing_a_relaxation_job_in_no_grouped_analysis_leaves_groupings_and_pins(
    project,
) -> None:
    _service, doc, host = project
    _low_a, low_b, _high, grouped = two_site_project(doc, host)
    ungrouped = default_workspace_state(
        name="Ungrouped",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        host_structure_id=host.id,
        job_ids=[relaxation_job_id(doc, low_b)],
    )
    store_workspaces(doc, grouped, ungrouped)
    pin_analysis_workspace(doc, grouped["id"])
    pins_before = muon_sites_summary_snapshots(doc)
    records_before = _cluster_records(doc, grouped["id"])

    assert relaxation_removal_note(doc, [relaxation_job_id(doc, low_b)]) == ""
    remove_relaxation_jobs(doc, low_b)

    kept = find_analysis_workspace(doc, grouped["id"])
    assert kept is not None
    assert kept["clustering"] == grouped["clustering"]
    assert muon_sites_summary_snapshots(doc) == pins_before
    assert [record.id for record in _cluster_records(doc, grouped["id"])] == [
        record.id for record in records_before
    ]
    assert all(record.pinned for record in _cluster_records(doc, grouped["id"]))
    emptied = find_analysis_workspace(doc, ungrouped["id"])
    assert emptied is not None
    assert emptied["job_ids"] == []
    assert emptied["clustering"]["result"] is None


def test_removing_jobs_across_two_analyses_clears_both_and_survives_reload(project) -> None:
    service, doc, host = project
    low_a, _low_b, high, positive = two_site_project(doc, host)
    mu_low, mu_high, muonium = _muonium_project(doc, host)
    store_workspaces(doc, positive, muonium)
    pin_analysis_workspace(doc, positive["id"])
    pin_analysis_workspace(doc, muonium["id"])
    assert set(muon_sites_summary_snapshots(doc)) == {
        POSITIVE_MUON_CHARGE_STATE,
        MUONIUM_CHARGE_STATE,
    }

    remove_relaxation_jobs(doc, high, low_a, mu_high)

    expected_jobs = {positive["id"]: [], muonium["id"]: [str(relaxation_job_id(doc, mu_low))]}
    for workspace_id, job_ids in expected_jobs.items():
        updated = find_analysis_workspace(doc, workspace_id)
        assert updated is not None
        assert updated["job_ids"] == job_ids
        assert updated["clustering"]["result"] is None
        assert _cluster_records(doc, workspace_id) == []
    assert muon_sites_summary_snapshots(doc) == {}

    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)
    for workspace_id, job_ids in expected_jobs.items():
        restored = find_analysis_workspace(reloaded, workspace_id)
        assert restored is not None
        assert restored["job_ids"] == job_ids
        assert restored["clustering"]["result"] is None
        assert _cluster_records(reloaded, workspace_id) == []
    assert muon_sites_summary_snapshots(reloaded) == {}
    assert not any(record.pinned for record in stopping_sites(reloaded))


def test_a_job_whose_removal_is_refused_keeps_its_analysis_grouping_and_pin(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, high, positive = two_site_project(doc, host)
    _mu_low, mu_high, muonium = _muonium_project(doc, host)
    store_workspaces(doc, positive, muonium)
    pin_analysis_workspace(doc, positive["id"])
    pin_analysis_workspace(doc, muonium["id"])
    muonium_before = find_analysis_workspace(doc, muonium["id"])
    cleanup = JobFileCleanup(
        document_getter=lambda: doc,
        job_output_directory=lambda _job: None,
        job_seed_name=lambda job: job.label,
    )
    going = cleanup.plan_item([doc.jobs[relaxation_job_id(doc, high)]])
    refused = replace(
        cleanup.plan_item([doc.jobs[relaxation_job_id(doc, mu_high)]]),
        refusal="- mu_high: its folder is a link",
    )

    outcome = cleanup.execute([going, refused], choose_disposition=pytest.fail, stop_on_error=False)

    assert outcome.cleaned == (going,)
    assert relaxation_job_id(doc, mu_high) in doc.jobs
    assert find_analysis_workspace(doc, positive["id"])["clustering"]["result"] is None
    assert find_analysis_workspace(doc, muonium["id"]) == muonium_before
    assert list(muon_sites_summary_snapshots(doc)) == [MUONIUM_CHARGE_STATE]
    assert len(_cluster_records(doc, muonium["id"])) == 2
    assert all(record.pinned for record in _cluster_records(doc, muonium["id"]))


def test_the_removal_note_names_each_grouped_analysis_and_each_pin(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, positive = two_site_project(doc, host)
    mu_low, _mu_high, muonium = _muonium_project(doc, host)
    positive["name"] = "Positive muon analysis"
    store_workspaces(doc, positive, muonium)
    high_job = relaxation_job_id(doc, high)
    mu_job = relaxation_job_id(doc, mu_low)

    assert relaxation_removal_note(doc, [high_job]) == (
        "The grouping of analysis 'Positive muon analysis' will be cleared."
    )
    pin_analysis_workspace(doc, positive["id"])
    assert relaxation_removal_note(doc, [high_job, relaxation_job_id(doc, low_a)]) == (
        "The grouping of analysis 'Positive muon analysis' will be cleared and its sites "
        "unpinned from the Muon Sites summary."
    )
    assert relaxation_removal_note(doc, [mu_job, high_job]) == (
        "The groupings of analyses 'Positive muon analysis' and 'Muonium analysis' will be "
        "cleared and the sites of 'Positive muon analysis' unpinned from the Muon Sites summary."
    )
    pin_analysis_workspace(doc, muonium["id"])
    assert relaxation_removal_note(doc, [mu_job, high_job]) == (
        "The groupings of analyses 'Positive muon analysis' and 'Muonium analysis' will be "
        "cleared and their sites unpinned from the Muon Sites summary."
    )
    assert relaxation_removal_note(doc, [relaxation_job_id(doc, low_b)]) == ""
    assert relaxation_removal_note(None, [high_job]) == ""


def test_the_removal_note_names_two_unpinned_analyses_of_one_relaxation(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, high, first = two_site_project(doc, host)
    second = clustered_workspace(host, [ClusterSpec(1, relaxation_job_id(doc, high))], name="Copy")
    store_workspaces(doc, first, second)

    assert relaxation_removal_note(doc, [relaxation_job_id(doc, high)]) == (
        "The groupings of analyses 'Analysis' and 'Copy' will be cleared."
    )


def test_a_job_in_two_analyses_keeps_the_first_record_a_downstream_row_uses(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, high, first = two_site_project(doc, host)
    second = clustered_workspace(host, [ClusterSpec(1, relaxation_job_id(doc, high))], name="Copy")
    store_workspaces(doc, first, second)
    (key,) = [
        candidate.key
        for candidate in eligible_quantum_source_candidates(doc)
        if candidate.job.id == relaxation_job_id(doc, high)
    ]
    hyperfine = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        # Chosen for the page, as ``Add sites…`` keeps it.
        parameters={
            "configuration": {
                "sources": [{"key": key, "label": "Row A"}],
                SELECTED_SOURCES_KEY: [key],
            }
        },
    )
    doc.calculations[hyperfine.id] = hyperfine
    (named,) = [
        record
        for record in _cluster_records(doc, first["id"])
        if record.representative_job_id == relaxation_job_id(doc, high)
    ]
    rename_stopping_site(doc, named.id, "Interstitial")
    set_site_notes(doc, named.id, "Seen at 5 K.")

    remove_relaxation_jobs(doc, high)

    # Both groupings are cleared together, so the named record is the one kept, stale.
    (kept,) = [record for record in stopping_sites(doc) if record.source_key == key]
    assert (kept.id, kept.name, kept.notes) == (named.id, "Interstitial", "Seen at 5 K.")
    # Its relaxation is gone, and that reason wins over the cleared grouping.
    assert kept.stale_reason == STALE_RELAXATION_REASON
    for workspace in (first, second):
        assert find_analysis_workspace(doc, workspace["id"])["clustering"]["result"] is None


def test_release_and_reconcile_relaxations_covers_workspace_single_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.domain.enums import JobStatus
    from mufinder.domain.models import Job
    from mufinder.services import analysis_workspaces as workspaces_module
    from mufinder.services.analysis_workspaces import release_and_reconcile_relaxations
    from mufinder.services.stopping_sites import reconcile_stopping_sites

    _service, doc, host = host_project(tmp_path)
    low_a, low_b, high, workspace = two_site_project(doc, host)
    pin_analysis_workspace(doc, workspace["id"])
    high_job = doc.jobs[relaxation_job_id(doc, high)]
    low_b_job = doc.jobs[relaxation_job_id(doc, low_b)]

    # Non-muon jobs do nothing.
    other_job = Job(label="pristine", workflow_stage=WorkflowStage.PRISTINE_RELAXATION)
    assert release_and_reconcile_relaxations(doc, [other_job]) == ()
    assert find_analysis_workspace(doc, workspace["id"])["clustering"]["result"] is not None

    # A muon relaxation NOT in any workspace still reconciles its single-relaxation site.
    assert any(r.representative_job_id == low_b_job.id for r in stopping_sites(doc))
    low_b_job.status = JobStatus.DEFINED
    assert release_and_reconcile_relaxations(doc, [low_b_job]) == ()
    assert not any(r.representative_job_id == low_b_job.id for r in stopping_sites(doc))
    assert find_analysis_workspace(doc, workspace["id"])["clustering"]["result"] is not None

    # A member relaxation leaves the workspace, clears its grouping, unpins, and is idempotent.
    high_job.status = JobStatus.DEFINED
    released = release_and_reconcile_relaxations(doc, [high_job])
    assert len(released) == 1
    assert released[0].grouping_cleared is True
    assert released[0].unpinned_charge_states == (POSITIVE_MUON_CHARGE_STATE,)
    assert muon_sites_summary_snapshots(doc) == {}
    assert reconcile_stopping_sites(doc) == set()
    assert release_and_reconcile_relaxations(doc, [high_job]) == ()

    # If release_removed_relaxations raises, fallback reconciliation still runs without raising.
    low_a_job = doc.jobs[relaxation_job_id(doc, low_a)]
    low_a_job.status = JobStatus.DEFINED
    monkeypatch.setattr(
        workspaces_module,
        "release_removed_relaxations",
        lambda _doc, _ids: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert release_and_reconcile_relaxations(doc, [low_a_job]) == ()
    assert not any(r.representative_job_id == low_a_job.id for r in stopping_sites(doc))


def test_set_analysis_workspaces_carries_over_preserved_annotations_and_clears_on_host_change(
    project,
) -> None:
    from mufinder.services.analysis_grouping import cleared_clustering_state

    service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    (first, _second) = _cluster_records(doc, workspace["id"])
    assert rename_stopping_site(doc, first.id, "Custom A")
    assert set_site_notes(doc, first.id, "Saved note")

    cleared = {**workspace, "clustering": cleared_clustering_state(workspace["clustering"])}
    set_analysis_workspaces(doc, [cleared])
    (entity,) = doc.analysis_workspaces.values()
    preserved = list(entity.preserved_site_annotations)
    assert len(preserved) == 1

    # UI view dicts never expose internal preserved_site_annotations.
    (read,) = analysis_workspaces(doc)
    assert "preserved_site_annotations" not in read

    # Editing workspace name or view state carries over preserved_site_annotations.
    read["name"] = "Renamed analysis"
    read["show_shifted_positions"] = True
    set_analysis_workspaces(doc, [read])
    (entity,) = doc.analysis_workspaces.values()
    assert entity.preserved_site_annotations == preserved

    # Switching host_structure_id clears preserved_site_annotations (coordinates belong to old host).
    other_host = host_structure()
    service.add_structure(doc, other_host)
    read["host_structure_id"] = str(other_host.id)
    set_analysis_workspaces(doc, [read])
    (entity,) = doc.analysis_workspaces.values()
    assert entity.preserved_site_annotations == []
