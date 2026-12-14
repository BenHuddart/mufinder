"""What reclassifying a catalogued site offers, and what its confirmation says it changes."""

from __future__ import annotations

from pathlib import Path

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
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
    set_stopping_site_kind,
    stopping_sites,
)
from tests.support.uep_results import store_grouped_uep_search
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_SET_CALC_TYPE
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


def test_a_grouped_site_s_preview_names_its_workspace_siblings_pins_and_rows(
    tmp_path: Path,
) -> None:
    doc, _host, low_a, site = _grouped_project(tmp_path)
    _hop_from(doc, site, low_a)
    field_row = MagneticFieldRow(label="B scan", stopping_site_id=site.id)
    doc.magnetic_field_rows[field_row.id] = field_row

    preview = preview_stopping_site_kind_change(doc, site.id, "transition_state")

    assert preview.can_change
    assert preview.detached_workspace_names == ("Analysis",)
    assert preview.cleared_grouped_workspace_names == ("Analysis",)
    assert preview.sibling_site_names == ("4b · site 2",)
    assert preview.stale_hop_keys == ("hop-1",)
    impact = site_reclassification_impact(doc, preview)
    assert impact.detail == (
        "Its custom name and notes are kept. This detaches the site from 1 analysis "
        "workspace ('Analysis'), clears the entire grouping (including sibling sites) in "
        "'Analysis', and clears the pinned Muon Sites summary for the positive muon. 1 sibling "
        "site loses the grouping; custom names and notes are kept. 2 unsubmitted downstream rows "
        "using this site as an equilibrium stopping site will be marked stale; completed "
        "results are kept."
    )
    assert impact.names.splitlines() == [
        "Sibling sites: '4b · site 2'",
        "Marked stale: Magnetic Fields: 'B scan'",
        "Marked stale: Energy Barriers: '8c · site 1 → 4b · site 2'",
        "Hops that read stale: '8c · site 1 → 4b · site 2'",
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


def test_the_preview_matches_what_reclassifying_changes(tmp_path: Path) -> None:
    doc, _host, low_a, site = _grouped_project(tmp_path)
    _hop_from(doc, site, low_a)
    sibling = next(record for record in stopping_sites(doc) if record.name == "4b · site 2")
    preview = preview_stopping_site_kind_change(doc, site.id, "transition_state")

    outcome = set_stopping_site_kind(doc, site.id, "transition_state")

    assert outcome.detached_workspace_ids == preview.detached_workspace_ids
    assert outcome.marked_stale_rows == preview.affected_unsubmitted_rows
    assert doc.stopping_sites[site.id].origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
    # The sibling's relaxation stays in the catalogue as a stopping site, ungrouped.
    (kept,) = [
        record
        for record in stopping_sites(doc)
        if record.representative_job_id == sibling.representative_job_id
    ]
    assert kept.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN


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
