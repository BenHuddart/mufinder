"""Behaviour tests for the stored relaxation analysis workspaces and their summary pins."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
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
from mufinder.services.project_service import ProjectService
from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces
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
