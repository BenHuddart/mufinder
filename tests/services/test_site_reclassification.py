"""What reclassifying a catalogued site offers, and what its confirmation says it changes."""

from __future__ import annotations

import copy
from pathlib import Path
from uuid import UUID

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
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
    rich_reclassification_project,
    seed_energy_barriers_document,
)
from tests.support.muon_sites import host_project, two_site_project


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
    assert impact.detail == (
        "It takes the default name '2a · TS 1'; its notes are kept. This detaches the site "
        "from 1 analysis workspace ('Analysis'), clears the entire grouping (including sibling "
        "sites) in 'Analysis', and clears the pinned Muon Sites summary for the positive "
        "muon; site names taken from that summary revert to their defaults. 1 sibling site "
        "loses the grouping and becomes an ungrouped relaxation under a default name. 1 "
        "downstream row reads stale; completed results are kept."
    )
    assert impact.names.splitlines() == [
        "Sibling site '4b · site 2' → 'high'",
        "Reads stale: Energy Barriers: '8c · site 1 → 4b · site 2'",
    ]
    # Only the hop a window shows is said to go stale.
    shown = site_reclassification_impact(doc, preview, shown_hop_key="hop-1")
    assert shown.detail.endswith(
        "The hop shown, '8c · site 1 → 4b · site 2', will go stale: a hop needs a stopping "
        "site at each end."
    )
    assert (
        "will go stale"
        not in site_reclassification_impact(doc, preview, shown_hop_key="hop-2").detail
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
    assert impact.detail == (
        "Its custom name and notes are kept. This detaches the site from 2 analysis "
        "workspaces ('Cluster set', 'Other analysis'), clears the entire grouping (including "
        "sibling sites) in 'Cluster set', and clears the pinned Muon Sites summary for the "
        "positive muon; site names taken from that summary revert to their defaults. 2 "
        "sibling sites lose the grouping and become ungrouped relaxations under default "
        "names; custom names and notes are not carried over. Default transition-state names "
        "are numbered in order, relaxed first and then by energy, so 1 other transition "
        "state is renumbered. 3 downstream rows read stale, 1 downstream row changes status "
        "and 1 downstream row loses its site; completed results are kept. The hop shown, "
        "'siteA → Mid custom · 1.25 Å', will go stale: a hop needs a stopping site at each "
        "end."
    )
    assert impact.names.splitlines() == [
        "Sibling site 'Sibling custom' → 'Sib two' (custom name not carried over)",
        "Sibling site '4e · site 3' → 'Sib three' (notes not carried over)",
        "Renamed '8c · TS 1' → '8c · TS 2'",
        "Reads stale: Hyperfine Coupling: 'Mid custom'",
        "Reads stale: Energy Barriers: 2 of 3 hops named 'siteA → Mid custom · 1.25 Å'",
        "Changes status: Magnetic Fields: 'B scan': ready → failed",
        "Loses its site: Magnetic Fields: 'Sib field'",
    ]

    outcome = set_stopping_site_kind(document, site.id, "transition_state")

    after_records = _records(document)
    # The site keeps its name and notes.
    assert after_records[site.id].name == "Mid custom"
    assert after_records[site.id].notes == "notes on X"
    # The siblings are new records under default names, without the custom name or notes.
    for sibling, default in (
        (project.sibling_two, "Sib two"),
        (project.sibling_three, "Sib three"),
    ):
        assert sibling.id not in after_records
        (rebuilt,) = [
            r
            for r in after_records.values()
            if r.representative_job_id == sibling.representative_job_id
        ]
        assert (rebuilt.name, rebuilt.name_is_custom, rebuilt.notes) == (default, False, "")
    # The one other renamed record is the transition state renumbered.
    renamed = {
        before_names[record_id]: record.name
        for record_id, record in after_records.items()
        if record_id in before_names
        and record_id != site.id
        and record.name != before_names[record_id]
    }
    assert renamed == {"8c · TS 1": "8c · TS 2"}
    # Rows, as their pages read them: B scan fails, Sib field's site is gone and the
    # Hyperfine Coupling row is greyed as stale.
    fields = {row.label: row for row in document.magnetic_field_rows.values()}
    assert magnetic_field_row_status_detail(document, fields["B scan"]).status == "failed"
    assert before_fields["Sib field"] not in document.stopping_sites
    assert magnetic_field_row_status_detail(document, fields["Sib field"]).status == "stale"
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

    assert impact.detail == (
        "Its custom name and notes are kept. It returns as an ungrouped relaxation and does "
        "not rejoin its analysis workspaces, grouping or pinned summary; sibling sites keep "
        "the names they have now. Default transition-state names are numbered in order, "
        "relaxed first and then by energy, so 1 other transition state is renumbered. 3 "
        "downstream rows no longer read stale and 1 downstream row changes status; completed "
        "results are kept."
    )
    assert impact.names.splitlines() == [
        "Renamed '8c · TS 2' → '8c · TS 1'",
        "No longer reads stale: Hyperfine Coupling: 'Mid custom'",
        "No longer reads stale: Energy Barriers: 2 of 3 hops named 'siteA → Mid custom · 1.25 Å'",
        "Changes status: Magnetic Fields: 'B scan': failed → ready",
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

    assert impact.detail.endswith(
        "3 downstream rows no longer read stale; completed results are kept."
    )
    # The hops as the Hops table names them now, with the site a transition state.
    assert impact.names.splitlines() == [
        "No longer reads stale: Energy Barriers: 'siteA → 8c · TS 1 · 2.5 Å' (3 hops)"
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
    assert impact.names.splitlines() == [
        "Renamed '8c · TS 2' → '8c · TS 1'",
        "Reads stale: Energy Barriers: 'siteA → siteB · 2.5 Å'",
        "Reads stale: Energy Barriers: 'neb-only · 2.5 Å'",
        "No longer reads stale: Hyperfine Coupling: 'Mid custom'",
        "No longer reads stale: Energy Barriers: 2 of 3 hops named 'siteA → Mid custom · 1.25 Å'",
        "Changes status: Magnetic Fields: 'B scan': failed → ready",
    ]
    outcome = set_stopping_site_kind(document, site.id, "stopping_site")
    assert "energy_barriers_saddle:neb-only" in outcome.marked_stale_rows
    assert "energy_barriers_saddle:hop-band" not in outcome.marked_stale_rows
