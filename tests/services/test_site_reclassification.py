"""What reclassifying a catalogued site offers, and what its confirmation says it changes."""

from __future__ import annotations

import copy
from pathlib import Path
from uuid import UUID

import pytest

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    CalculationDefinition,
    MagneticFieldRow,
)
from mufinder.services.muon_sites_summary import store_muon_sites_summary_snapshot
from mufinder.services.site_reclassification import (
    MARK_AS_STOPPING_SITE_TEXT,
    MARK_AS_TRANSITION_STATE_TEXT,
    RELAX_BEFORE_MARKING_TEXT,
    site_reclassification_impact,
    site_reclassification_offer,
)
from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
from mufinder.services.stopping_sites import (
    create_transition_state_site,
    preview_stopping_site_kind_change,
    reconcile_stopping_sites,
    relaxed_site_rows,
    set_stopping_site_kind,
    stopping_sites,
)
from tests.support.uep_results import store_grouped_uep_search
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_SET_CALC_TYPE
from mufinder.services.energy_barrier_hops import (
    energy_barrier_hop_keeps_status,
    energy_barrier_hop_stale_reason,
    energy_barrier_neb_definitions,
)
from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
from mufinder.services.project_document import active_definition
from mufinder.services.project_service import ProjectService
from mufinder.workflow.hyperfine import HYPERFINE_SET_CALC_TYPE
from mufinder.services.source_candidates import energy_barrier_generated_sources
from tests.support.energy_barriers import (
    grouped_siblings_project,
    sibling_state,
    rich_reclassification_project,
    seed_energy_barriers_document,
)
from tests.support.muon_sites import host_project, two_site_project


def _short(detail: str) -> str:
    """The confirmation's main text is at most two short sentences; the details carry the rest."""

    assert detail
    assert len(detail) <= 200, detail
    assert detail.count(". ") + 1 <= 2 and detail.endswith("."), detail
    return detail


def _grouped_project(tmp_path: Path):
    _service, doc, host = host_project(tmp_path, "Reclassify")
    low_a, _low_b, _high, workspace = two_site_project(doc, host)
    store_muon_sites_summary_snapshot(
        doc,
        POSITIVE_MUON_CHARGE_STATE,
        {"workspace_id": workspace["id"], "host_structure_id": workspace["host_structure_id"]},
    )
    site = next(record for record in stopping_sites(doc) if record.name == "8c · site 1")
    return doc, host, low_a, site


def _hop_from(doc, site, low_a, key: str = "hop-1") -> None:
    source = {
        "key": key,
        "label": "8c · site 1 → 4b · site 2",
        "reactant_job_id": str(site.representative_job_id),
        "reactant_site_id": str(low_a.id),
        "charge_state": POSITIVE_MUON_CHARGE_STATE,
    }
    doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {"generated_sources": [dict(source)]}
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={"configuration": {"sources": [dict(source)]}},
    )
    doc.calculations[definition.id] = definition


def test_a_grouped_site_s_confirmation_names_its_workspace_sibling_pin_and_hop(
    tmp_path: Path,
) -> None:
    doc, _host, low_a, site = _grouped_project(tmp_path)
    _hop_from(doc, site, low_a)
    # A row with no host reads stale already: the change does not change it.
    field_row = MagneticFieldRow(label="B scan", stopping_site_id=site.id)
    doc.magnetic_field_rows[field_row.id] = field_row

    preview = preview_stopping_site_kind_change(doc, site.id, "transition_state")

    assert preview.can_change
    assert preview.detached_workspace_names == ("Analysis",)
    assert preview.cleared_grouped_workspace_names == ("Analysis",)
    assert preview.sibling_site_names == ("4b · site 2",)
    assert preview.endpoint_hop_keys == ("hop-1",)
    impact = site_reclassification_impact(doc, preview)
    assert _short(impact.detail) == (
        "This detaches the site from 1 analysis workspace, clears 1 grouping and the pinned "
        "summary, and changes 1 downstream row."
    )
    assert impact.names.splitlines() == [
        "This site takes the default name '2a · TS 1' and keeps its notes",
        "Leaves analysis workspace: 'Analysis'",
        "Clears the grouping in 'Analysis', sibling sites included",
        "Clears the pinned Muon Sites summary for the positive muon; site names taken from it "
        "revert to their defaults",
        "Sibling site becomes an ungrouped relaxation and keeps its notes and the rows that use it",
        "Sibling site '4b · site 2' → 'high'",
        "Reads stale: Energy Barriers: '8c · site 1 → 4b · site 2'",
        "Completed downstream results are kept",
    ]
    # Only the hop a window shows is said to go stale.
    shown = site_reclassification_impact(doc, preview, shown_hop_key="hop-1")
    assert _short(shown.detail) == (
        "This detaches the site from 1 analysis workspace, clears 1 grouping and the pinned "
        "summary, and changes 1 downstream row. The hop shown will go stale."
    )
    assert "will go stale" not in _short(
        site_reclassification_impact(doc, preview, shown_hop_key="hop-2").detail
    )


def _records(document) -> dict:
    return {record.id: record for record in stopping_sites(document)}


def test_the_confirmation_says_what_reclassifying_really_changes(tmp_path: Path) -> None:
    """Every claim of the rich case's confirmation is checked against the project after."""

    project = rich_reclassification_project(ProjectService(), tmp_path)
    document = project.document
    site = project.site
    preview = preview_stopping_site_kind_change(document, site.id, "transition_state")
    before_names = {record.id: record.name for record in stopping_sites(document)}
    before_fields = {
        row.label: row.stopping_site_id for row in document.magnetic_field_rows.values()
    }

    def state():
        return copy.deepcopy(
            (
                document.project,
                document.sites,
                document.calculations,
                document.analysis_workspaces,
                document.stopping_sites,
                document.magnetic_field_rows,
                document.ui_state,
                document.structures,
                document.jobs,
                document.runs,
                document.results,
                document.provenance,
            )
        )

    snapshot = state()
    journal = document.project_root / "provenance.jsonl"
    on_disk = journal.read_bytes() if journal.exists() else b""

    # A failed job bound only in an earlier NEB definition keeps nothing: the tooltip's
    # rule, the confirmation's and the row's are the one rule.
    definition, definitions = energy_barrier_neb_definitions(document)
    keeps = {
        key: energy_barrier_hop_keeps_status(
            document, key, definition=definition, definitions=definitions
        )
        for key in preview.endpoint_hop_keys
    }
    assert keeps == {"hop-to-x": False, "hop-band": True, "hop-failed": False}

    impact = site_reclassification_impact(document, preview, shown_hop_key="hop-failed")

    # Wording the confirmation leaves the project as it was.
    assert state() == snapshot
    # Nor is anything written to disk, the provenance journal included.
    assert (journal.read_bytes() if journal.exists() else b"") == on_disk
    assert _short(impact.detail) == (
        "This detaches the site from 2 analysis workspaces, clears 1 grouping and the pinned "
        "summary, and changes 4 downstream rows. The hop shown will go stale."
    )
    assert impact.names.splitlines() == [
        "This site keeps its custom name and notes",
        "Leaves analysis workspaces: 'Cluster set', 'Other analysis'",
        "Clears the grouping in 'Cluster set', sibling sites included",
        "Clears the pinned Muon Sites summary for the positive muon; site names taken from it "
        "revert to their defaults",
        "Sibling sites become ungrouped relaxations and keep their notes and the rows that "
        "use them",
        "Sibling site 'Sibling custom' keeps its name",
        "Sibling site '4e · site 3' → 'Sib three'",
        "Renamed '8c · TS 1' → '8c · TS 2'",
        "Reads stale: Hyperfine Coupling: 'Mid custom'",
        "Reads stale: Energy Barriers: 2 of 3 hops named 'siteA → Mid custom · 1.25 Å'",
        "Changes status: Magnetic Fields: 'B scan': ready → failed",
        "Completed downstream results are kept",
    ]

    outcome = set_stopping_site_kind(document, site.id, "transition_state")

    after_records = _records(document)
    # The site keeps its name and notes.
    assert after_records[site.id].name == "Mid custom"
    assert after_records[site.id].notes == "notes on X"
    # The siblings are the same records, now ungrouped relaxations: the custom name and
    # the notes stay, and the sibling without a custom name takes its relaxation's name.
    for sibling, expected in (
        (project.sibling_two, ("Sibling custom", True, "")),
        (project.sibling_three, ("Sib three", False, "notes on sib three")),
    ):
        kept = after_records[sibling.id]
        assert kept.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        assert (kept.name, kept.name_is_custom, kept.notes) == expected
    # The one other renamed record is the transition state renumbered.
    renamed = {
        before_names[record_id]: record.name
        for record_id, record in after_records.items()
        if record_id in before_names
        and record_id not in (site.id, project.sibling_two.id, project.sibling_three.id)
        and record.name != before_names[record_id]
    }
    assert renamed == {"8c · TS 1": "8c · TS 2"}
    # Rows, as their pages read them: B scan fails, Sib field keeps its site and its
    # status, and the Hyperfine Coupling row is greyed as stale.
    fields = {row.label: row for row in document.magnetic_field_rows.values()}
    assert magnetic_field_row_status_detail(document, fields["B scan"]).status == "failed"
    assert fields["Sib field"].stopping_site_id == before_fields["Sib field"]
    assert magnetic_field_row_status_detail(document, fields["Sib field"]).status == "ready"
    hyperfine = active_definition(
        document, WorkflowStage.HYPERFINE_COUPLING, calc_type=HYPERFINE_SET_CALC_TYPE
    )
    (row,) = relaxed_site_rows(document, hyperfine)
    assert (row.name, row.stale_reason) == ("Mid custom", "Reclassified as a transition state.")
    assert outcome.changed
    # Hops: those without a job in the active definition or a band read stale, as the
    # rows read them; the hop with a band keeps its status.
    stale = {
        str(source["key"]): energy_barrier_hop_stale_reason(
            document, source, definition=definition, definitions=definitions
        )
        for source in energy_barrier_generated_sources(document)
    }
    assert {key for key, reason in stale.items() if reason} == {"hop-to-x", "hop-failed"}


def test_the_offer_says_why_a_site_cannot_be_reclassified(tmp_path: Path) -> None:
    doc, host, _low_a, site = _grouped_project(tmp_path)
    store_grouped_uep_search(doc, host, label="UEP", minima=[((0.25, 0.25, 0.25), -16.0, 2)])
    uep = next(r for r in stopping_sites(doc) if r.origin_kind == STOPPING_SITE_UEP_ORIGIN)
    unrelaxed = create_transition_state_site(doc, (0.5, 0.5, 0.5), name="TS 1")

    stopping = site_reclassification_offer(doc, site.id)
    assert (stopping.enabled, stopping.label, stopping.target_kind) == (
        True,
        MARK_AS_TRANSITION_STATE_TEXT,
        "transition_state",
    )
    assert stopping.preview is not None and stopping.preview.can_change
    refused = site_reclassification_offer(doc, uep.id)
    assert not refused.enabled and "UEP" in refused.tooltip
    ts = site_reclassification_offer(doc, unrelaxed.id)
    assert (ts.enabled, ts.label, ts.tooltip) == (
        False,
        MARK_AS_STOPPING_SITE_TEXT,
        RELAX_BEFORE_MARKING_TEXT,
    )
    nothing = site_reclassification_offer(doc, None)
    assert (nothing.enabled, nothing.tooltip) == (False, "")


def _page_rows(document) -> dict:
    """Each compared downstream row's status, as its page reads it."""

    definition, definitions = energy_barrier_neb_definitions(document)
    hyperfine = active_definition(
        document, WorkflowStage.HYPERFINE_COUPLING, calc_type=HYPERFINE_SET_CALC_TYPE
    )
    rows = {
        ("Hyperfine Coupling", row.name): bool(row.stale_reason)
        for row in relaxed_site_rows(document, hyperfine)
    }
    rows.update(
        {
            ("Magnetic Fields", row.label): str(
                magnetic_field_row_status_detail(document, row).status
            )
            for row in document.magnetic_field_rows.values()
        }
    )
    rows.update(
        {
            ("Energy Barriers", str(source["key"])): bool(
                energy_barrier_hop_stale_reason(
                    document, source, definition=definition, definitions=definitions
                )
            )
            for source in energy_barrier_generated_sources(document)
        }
    )
    return rows


def test_marking_a_transition_state_back_says_what_really_changes(tmp_path: Path) -> None:
    """The way back is no undo, and every row it brings back is named, checked against
    the pages' rows after the change."""

    project = rich_reclassification_project(ProjectService(), tmp_path)
    document = project.document
    site = project.site
    set_stopping_site_kind(document, site.id, "transition_state")
    preview = preview_stopping_site_kind_change(document, site.id, "stopping_site")
    before = _page_rows(document)

    impact = site_reclassification_impact(document, preview)

    assert _short(impact.detail) == "It returns ungrouped and changes 4 downstream rows."
    assert impact.names.splitlines() == [
        "This site keeps its custom name and notes",
        "Returns as an ungrouped relaxation and does not rejoin its analysis workspaces, "
        "grouping or pinned summary",
        "Sibling sites keep the names they have now",
        "Renamed '8c · TS 2' → '8c · TS 1'",
        "No longer reads stale: Hyperfine Coupling: 'Mid custom'",
        "No longer reads stale: Energy Barriers: 2 of 3 hops named 'siteA → Mid custom · 1.25 Å'",
        "Changes status: Magnetic Fields: 'B scan': failed → ready",
        "Completed downstream results are kept",
    ]
    names_before = {record.id: record.name for record in stopping_sites(document)}

    set_stopping_site_kind(document, site.id, "stopping_site")

    after = _page_rows(document)
    changed = {
        key: (before[key], after.get(key)) for key in before if before[key] != after.get(key)
    }
    assert changed == {
        ("Hyperfine Coupling", "Mid custom"): (True, False),
        ("Energy Barriers", "hop-to-x"): (True, False),
        ("Energy Barriers", "hop-failed"): (True, False),
        ("Magnetic Fields", "B scan"): ("failed", "ready"),
    }
    record = document.stopping_sites[site.id]
    assert (record.name, record.workspace_id, record.pinned) == ("Mid custom", None, False)
    assert not document.project.muon_sites_summary
    renamed = {
        names_before[record_id]: record.name
        for record_id, record in _records(document).items()
        if record_id in names_before and record.name != names_before[record_id]
    }
    assert renamed == {"8c · TS 2": "8c · TS 1"}


def test_marking_a_hop_s_own_site_back_names_every_hop_it_brings_back(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, _output = seed_energy_barriers_document(
        service, tmp_path, paths=3
    )
    reconcile_stopping_sites(document)
    final = next(
        record
        for record in stopping_sites(document)
        if record.representative_site_id == UUID(source["product_site_id"])
    )
    set_stopping_site_kind(document, final.id, "transition_state")
    assert all(
        _page_rows(document)[("Energy Barriers", key)]
        for key in ("source-key", "source-key-2", "source-key-3")
    )
    preview = preview_stopping_site_kind_change(document, final.id, "stopping_site")

    impact = site_reclassification_impact(document, preview)

    assert _short(impact.detail) == "It returns ungrouped and changes 3 downstream rows."
    # The hops as the Hops table names them now, with the site a transition state.
    assert impact.names.splitlines() == [
        "This site takes the default name 'siteB' and keeps its notes",
        "Returns as an ungrouped relaxation and does not rejoin its analysis workspaces, "
        "grouping or pinned summary",
        "Sibling sites keep the names they have now",
        "No longer reads stale: Energy Barriers: 'siteA → 8c · TS 1 · 2.5 Å' (3 hops)",
        "Completed downstream results are kept",
    ]
    set_stopping_site_kind(document, final.id, "stopping_site")
    assert not any(
        stale for (page, _key), stale in _page_rows(document).items() if page == "Energy Barriers"
    )


def test_marking_a_linked_saddle_back_names_the_links_that_read_stale(tmp_path: Path) -> None:
    """A saddle link reads stale on a hop without a job, wherever the link is held; a
    hop with a band keeps its status."""

    project = rich_reclassification_project(ProjectService(), tmp_path)
    document = project.document
    site = project.site
    set_stopping_site_kind(document, site.id, "transition_state")
    link = {"saddle_site_id": str(site.id), "saddle_source_key": site.source_key}
    generated = document.ui_state["energy_barriers_form"]["generated_sources"]
    for source in generated:
        if source["key"] in ("source-key", "hop-band"):
            source.update(link)
    neb_only = {**generated[0], "key": "neb-only", "label": "neb-only", **link}
    project.definition.parameters["configuration"]["sources"].append(neb_only)
    preview = preview_stopping_site_kind_change(document, site.id, "stopping_site")

    impact = site_reclassification_impact(document, preview)

    # The linked hop without a job and the link held only in the NEB definition read
    # stale; 'hop-band', with a band, keeps its status and is not named.
    assert _short(impact.detail) == "It returns ungrouped and changes 6 downstream rows."
    assert impact.names.splitlines()[3:] == [
        "Renamed '8c · TS 2' → '8c · TS 1'",
        "Reads stale: Energy Barriers: 'siteA → siteB · 2.5 Å'",
        "Reads stale: Energy Barriers: 'neb-only · 2.5 Å'",
        "No longer reads stale: Hyperfine Coupling: 'Mid custom'",
        "No longer reads stale: Energy Barriers: 2 of 3 hops named 'siteA → Mid custom · 1.25 Å'",
        "Changes status: Magnetic Fields: 'B scan': failed → ready",
        "Completed downstream results are kept",
    ]
    outcome = set_stopping_site_kind(document, site.id, "stopping_site")
    assert "energy_barriers_saddle:neb-only" in outcome.marked_stale_rows
    assert "energy_barriers_saddle:hop-band" not in outcome.marked_stale_rows


@pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
def test_reclassifying_a_grouped_site_keeps_each_sibling_s_record_and_rows(
    tmp_path: Path, charge_state: str
) -> None:
    """The siblings leave the grouping as ungrouped relaxations, each the same record:
    its id, custom name and notes, and every row that uses it stays attached."""

    service = ProjectService()
    project = grouped_siblings_project(service, tmp_path, charge_state=charge_state)
    document = project.document
    custom_key = project.custom.source_key
    noted_key = project.noted.source_key

    set_stopping_site_kind(document, project.site.id, "transition_state")

    custom = document.stopping_sites[project.custom.id]
    noted = document.stopping_sites[project.noted.id]
    for record, key in ((custom, custom_key), (noted, noted_key)):
        assert record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        assert (record.workspace_id, record.cluster_index, record.pinned) == (None, None, False)
        assert (record.source_key, record.stale_reason, record.charge_state) == (
            key,
            "",
            charge_state,
        )
    # A sibling without a custom name takes its relaxation's name, as any ungrouped
    # relaxation does.
    expected = {
        "custom": ("Sibling custom", True, ""),
        "noted": ("Sib three", False, "notes on sib three"),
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

    # Marking the site back as a stopping site leaves the siblings as they are.
    set_stopping_site_kind(reloaded, project.site.id, "stopping_site")
    assert sibling_state(reloaded, project) == expected


def test_regrouping_after_a_reclassification_takes_the_siblings_back(tmp_path: Path) -> None:
    """Grouping the cleared analysis again makes the siblings its cluster sites again,
    each the same record with the name and notes it has now."""

    from mufinder.services.analysis_workspaces import find_analysis_workspace
    from mufinder.services.stopping_sites import rename_stopping_site, set_site_notes
    from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    set_stopping_site_kind(document, project.site.id, "transition_state")
    # Renamed while ungrouped: the record's name now is the one it keeps.
    assert rename_stopping_site(document, project.custom.id, "Renamed sibling")
    assert set_site_notes(document, project.custom.id, "noted while ungrouped")

    workspace = find_analysis_workspace(document, project.workspace["id"])
    host = document.structures[document.project.host_structure_id]
    workspace["clustering"] = clustered_workspace(
        host,
        [
            ClusterSpec(1, project.custom.representative_job_id, (0.25, 0.75, 0.25), 0.0, "4d"),
            ClusterSpec(2, project.noted.representative_job_id, (0.25, 0.25, 0.75), 0.1, "4e"),
        ],
    )["clustering"]
    store_workspaces(document, workspace)

    custom = document.stopping_sites[project.custom.id]
    assert (custom.origin_kind, str(custom.workspace_id), custom.cluster_index) == (
        "cluster",
        project.workspace["id"],
        1,
    )
    assert (custom.name, custom.notes) == ("Renamed sibling", "noted while ungrouped")
    # The custom sibling's record is taken back, so its Magnetic Fields row stays on it.
    field_row = document.magnetic_field_rows[project.field_row.id]
    assert field_row.stopping_site_id == custom.id
    assert str(magnetic_field_row_status_detail(document, field_row).status) == "ready"
    assert reconcile_stopping_sites(document) == set()


@pytest.mark.parametrize("route", ["delete", "remove from analysis"])
def test_siblings_ungrouped_by_a_reclassification_stay_through_the_analysis_s_later_changes(
    tmp_path: Path, route: str
) -> None:
    """Once ungrouped, the siblings are ungrouped relaxations like any other: deleting
    the analysis or taking their relaxations out of it keeps each one's record, name,
    notes and rows."""

    from mufinder.services.analysis_workspaces import (
        delete_analysis_workspace,
        remove_relaxations_from_workspace,
    )

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    set_stopping_site_kind(document, project.site.id, "transition_state")
    expected = sibling_state(document, project)
    workspace_id = project.workspace["id"]

    if route == "delete":
        assert delete_analysis_workspace(document, workspace_id) == []
    else:
        jobs = [project.custom.representative_job_id, project.noted.representative_job_id]
        assert remove_relaxations_from_workspace(document, workspace_id, jobs) is not None

    assert sibling_state(document, project) == expected
    assert document.stopping_sites[project.custom.id].origin_kind == (
        STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
    )
    assert reconcile_stopping_sites(document) == set()


def test_a_sibling_another_analysis_added_after_its_grouping_keeps_its_record(
    tmp_path: Path,
) -> None:
    """A sibling's relaxation that another analysis holds ungrouped (added after its
    grouping was applied) is an ungrouped relaxation once the grouping is cleared, and
    keeps its record."""

    from mufinder.services.analysis_workspaces import analysis_workspaces
    from tests.support.muon_sites import (
        ClusterSpec,
        bind_muon_relaxation_row,
        clustered_workspace,
        store_workspaces,
    )

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    host = document.structures[document.project.host_structure_id]
    custom_job = project.custom.representative_job_id
    noted_job = project.noted.representative_job_id
    other = clustered_workspace(
        host, [ClusterSpec(1, noted_job, (0.25, 0.25, 0.75), 0.0, "4e")], name="Later"
    )
    # Labels follow the completed relaxations' order: the noted sibling's, then the
    # custom one's, which joined after the grouping (label 0).
    for record in (project.noted, project.custom):
        bind_muon_relaxation_row(
            document,
            document.sites[record.representative_site_id],
            document.jobs[record.representative_job_id],
            "positive_muon",
        )
    other["job_ids"] = [str(noted_job), str(custom_job)]
    result = other["clustering"]["result"]
    result["cluster_labels"] = [1, 0]
    result["clusters"][0]["representative_index"] = 0
    store_workspaces(document, *analysis_workspaces(document), other)
    assert document.stopping_sites[project.custom.id].workspace_id is not None

    set_stopping_site_kind(document, project.site.id, "transition_state")

    custom = document.stopping_sites[project.custom.id]
    assert custom.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
    assert custom.name == "Sibling custom"
    assert document.magnetic_field_rows[project.field_row.id].stopping_site_id == custom.id
    assert reconcile_stopping_sites(document) == set()


def test_reclassifying_a_site_of_another_host_keeps_its_siblings(tmp_path: Path) -> None:
    """Siblings keep their records whichever host is active when their site changes."""

    from tests.support.structures import host_structure

    service = ProjectService()
    project = grouped_siblings_project(service, tmp_path)
    document = project.document
    other_host = host_structure()
    service.add_structure(document, other_host)
    document.project.host_structure_id = other_host.id

    set_stopping_site_kind(document, project.site.id, "transition_state")

    custom = document.stopping_sites[project.custom.id]
    noted = document.stopping_sites[project.noted.id]
    assert (custom.origin_kind, custom.name) == (
        STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
        "Sibling custom",
    )
    assert noted.notes == "notes on sib three"


def test_a_sibling_s_cleared_name_and_notes_stay_cleared_when_regrouped(tmp_path: Path) -> None:
    """A sibling keeps its own name and notes once reclassification ungroups it, so
    clearing them is not undone by its analysis's grouping being re-applied."""

    from mufinder.services.analysis_workspaces import find_analysis_workspace
    from mufinder.services.stopping_sites import rename_stopping_site, set_site_notes
    from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    set_stopping_site_kind(document, project.site.id, "transition_state")
    assert rename_stopping_site(document, project.custom.id, "")
    assert set_site_notes(document, project.noted.id, "")

    workspace = find_analysis_workspace(document, project.workspace["id"])
    host = document.structures[document.project.host_structure_id]
    workspace["clustering"] = clustered_workspace(
        host,
        [
            ClusterSpec(1, project.custom.representative_job_id, (0.25, 0.75, 0.25), 0.0, "4d"),
            ClusterSpec(2, project.noted.representative_job_id, (0.25, 0.25, 0.75), 0.1, "4e"),
        ],
    )["clustering"]
    store_workspaces(document, workspace)

    custom = document.stopping_sites[project.custom.id]
    noted = document.stopping_sites[project.noted.id]
    assert (custom.origin_kind, custom.name_is_custom, custom.name) == (
        "cluster",
        False,
        "4d · site 1",
    )
    assert (noted.origin_kind, noted.notes) == ("cluster", "")


def test_a_sibling_kept_stale_by_a_row_keeps_its_name_as_the_confirmation_says(
    tmp_path: Path,
) -> None:
    """A sibling site its analysis regrouped away, kept stale by a Magnetic Fields row,
    is ungrouped by the reclassification like any sibling: it keeps its custom name, as
    the confirmation says, and the row stays on it."""

    from mufinder.services.analysis_workspaces import find_analysis_workspace
    from tests.support.muon_sites import (
        ClusterSpec,
        bind_muon_relaxation_row,
        clustered_workspace,
        store_workspaces,
    )

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    for record in (project.site, project.custom, project.noted):
        bind_muon_relaxation_row(
            document,
            document.sites[record.representative_site_id],
            document.jobs[record.representative_job_id],
            POSITIVE_MUON_CHARGE_STATE,
        )
    # Regroup with the custom sibling's relaxation a member of the noted sibling's cluster.
    workspace = find_analysis_workspace(document, project.workspace["id"])
    host = document.structures[document.project.host_structure_id]
    clustering = clustered_workspace(
        host,
        [
            ClusterSpec(1, project.site.representative_job_id, (0.5, 0.25, 0.25), 0.0, "4c"),
            ClusterSpec(2, project.noted.representative_job_id, (0.25, 0.25, 0.75), 0.1, "4e"),
        ],
    )["clustering"]
    # Labels index the analysis's relaxations in source order, which with no energies
    # read is their muon sites' label order: 'Sib three', 'Sib two', then the site's.
    clustering["result"]["cluster_labels"] = [2, 2, 1]
    workspace["clustering"] = clustering
    store_workspaces(document, workspace)
    (noted_cluster,) = [
        r
        for r in document.stopping_sites.values()
        if r.representative_job_id == project.noted.representative_job_id and not r.stale_reason
    ]
    assert project.custom.representative_job_id in noted_cluster.member_job_ids
    assert document.stopping_sites[project.custom.id].stale_reason

    preview = preview_stopping_site_kind_change(document, project.site.id, "transition_state")
    impact = site_reclassification_impact(document, preview)
    set_stopping_site_kind(document, project.site.id, "transition_state")

    assert _short(impact.detail) == (
        "This detaches the site from 1 analysis workspace, clears 1 grouping and the pinned "
        "summary, and changes 1 downstream row."
    )
    details = impact.names.splitlines()
    assert details[:5] == [
        "This site takes the default name '24h · TS 1' and keeps its notes",
        "Leaves analysis workspace: 'Cluster set'",
        "Clears the grouping in 'Cluster set', sibling sites included",
        "Clears the pinned Muon Sites summary for the positive muon; site names taken from it "
        "revert to their defaults",
        "Sibling sites become ungrouped relaxations and keep their notes and the rows that "
        "use them",
    ]
    # The siblings in the catalogue's order.
    assert set(details[5:7]) == {
        "Sibling site '4e · site 2' → 'Sib three'",
        "Sibling site 'Sibling custom' keeps its name",
    }
    assert details[7:] == [
        "Changes status: Magnetic Fields: 'Sib field': stale → ready",
        "Completed downstream results are kept",
    ]
    custom = document.stopping_sites[project.custom.id]
    assert (custom.origin_kind, custom.stale_reason, custom.name, custom.name_is_custom) == (
        STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
        "",
        "Sibling custom",
        True,
    )
    assert document.magnetic_field_rows[project.field_row.id].stopping_site_id == custom.id
    assert reconcile_stopping_sites(document) == set()


def test_a_sibling_grouped_by_two_analyses_keeps_the_name_its_row_s_analysis_gave_it(
    tmp_path: Path,
) -> None:
    """Two analyses group the same relaxations; only the later one names the sibling and
    has a row on it. Reclassifying their shared site clears both groupings, and the
    sibling's site keeps that name and the row, as the confirmation says."""

    from mufinder.services.analysis_workspaces import analysis_workspaces
    from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    host = document.structures[document.project.host_structure_id]
    earlier = clustered_workspace(
        host,
        [
            ClusterSpec(1, project.site.representative_job_id, (0.5, 0.25, 0.25), 0.0, "4c"),
            ClusterSpec(2, project.custom.representative_job_id, (0.25, 0.75, 0.25), 0.1, "4d"),
            ClusterSpec(3, project.noted.representative_job_id, (0.25, 0.25, 0.75), 0.2, "4e"),
        ],
        name="Earlier",
    )
    store_workspaces(document, earlier, *analysis_workspaces(document))

    preview = preview_stopping_site_kind_change(document, project.site.id, "transition_state")
    impact = site_reclassification_impact(document, preview)
    set_stopping_site_kind(document, project.site.id, "transition_state")

    assert _short(impact.detail) == (
        "This detaches the site from 2 analysis workspaces, clears 2 groupings and the pinned "
        "summary, and removes 3 other site records."
    )
    assert "Sibling site 'Sibling custom' keeps its name" in impact.names.splitlines()
    assert "Removed site record '4c · site 1'" in impact.names.splitlines()
    (custom,) = [
        r
        for r in document.stopping_sites.values()
        if r.representative_job_id == project.custom.representative_job_id
    ]
    assert (custom.id, custom.name, custom.name_is_custom) == (
        project.custom.id,
        "Sibling custom",
        True,
    )
    assert document.magnetic_field_rows[project.field_row.id].stopping_site_id == custom.id
    # The reclassified analysis's sibling with notes is the one its relaxation keeps.
    assert document.stopping_sites[project.noted.id].notes == "notes on sib three"
    assert reconcile_stopping_sites(document) == set()
