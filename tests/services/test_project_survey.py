"""Tests for the cell-survey positions in :mod:`mufinder.services.project_survey`."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, Job, MuonSite, StoppingSite
from mufinder.services.analysis_workspaces import set_analysis_workspaces
from mufinder.services.muon_sites_summary import store_muon_sites_summary_snapshot
from mufinder.services.project_service import ProjectService
from mufinder.services import project_survey
from mufinder.services.project_survey import (
    SurveyMarkerKind,
    discovered_sites_layer,
    pinned_sites_layer,
)
from tests.support.project_home import muon_project, pin_muon_sites
from tests.support.uep_results import store_search
from tests.support.structures import host_structure


def _positions(layer) -> list[tuple[float, float, float]]:
    return [tuple(round(value, 6) for value in marker.position) for marker in layer.markers]


def _without_relaxations(project) -> None:
    project.document.calculations.pop(project.definition.id)


_ANALYSIS_WS_ID = "11111111-1111-4111-8111-111111111111"
_OLD_ANALYSIS_WS_ID = "22222222-2222-4222-8222-222222222222"


def _analysis_workspace(
    host_id, *, workspace_id: str = _ANALYSIS_WS_ID, name: str = "Mu+ 2x2x2"
) -> dict[str, object]:
    return {
        "id": workspace_id,
        "name": name,
        "charge_state": "positive_muon",
        "host_structure_id": str(host_id),
        "clustering": {
            "result": {
                "clusters": [
                    {
                        "cluster_index": 1,
                        "size": 3,
                        "representative_fractional_position": [0.5, 0.25, 0.25],
                        "minimum_relative_energy_ev": 0.0,
                    },
                    {
                        "cluster_index": 2,
                        "size": 1,
                        "representative_fractional_position": [1.2, 0.5, 0.75],
                        "minimum_relative_energy_ev": 0.18,
                    },
                ],
                "wyckoff_assignments": [{"cluster_index": 1, "match": {"label": "3c"}}],
            }
        },
    }


def test_nothing_is_surveyed_without_a_host(tmp_path: Path) -> None:
    document = ProjectService().create_project(tmp_path / "none.mufinder", "None")

    assert discovered_sites_layer(document) is None
    assert pinned_sites_layer(document) is None


def test_candidates_on_the_active_host_are_shown_and_others_counted(tmp_path: Path) -> None:
    project = muon_project(tmp_path)
    _without_relaxations(project)
    stray = MuonSite(
        label="old", initial_fractional_position=[0.1, 0.1, 0.1], source_structure_id=uuid4()
    )
    project.document.sites[stray.id] = stray

    layer = discovered_sites_layer(project.document)

    assert layer.stage_key == "muon_candidates"
    assert layer.title == "2 candidate sites"
    assert {marker.kind for marker in layer.markers} == {SurveyMarkerKind.CANDIDATE}
    assert sorted(_positions(layer)) == [(0.2, 0.5, 0.75), (0.5, 0.2, 0.2)]
    assert layer.note == "1 from a previous host not shown"


def test_relaxations_show_where_each_muon_started_and_ended(tmp_path: Path) -> None:
    project = muon_project(tmp_path)

    layer = discovered_sites_layer(project.document)

    assert layer.title == "Positive muon · 1 of 2 relaxed"
    relaxed = next(marker for marker in layer.markers if marker.kind == SurveyMarkerKind.RELAXED)
    assert relaxed.position == pytest.approx((0.5, 0.25, 0.25))
    assert relaxed.start == pytest.approx((0.5, 0.2, 0.2))
    pending = next(marker for marker in layer.markers if marker.kind == SurveyMarkerKind.CANDIDATE)
    assert pending.position == pytest.approx((0.2, 0.5, 0.75))
    assert pending.detail == "mu2 · running"
    # What Photo mode follows each by: the relaxation, and the site it is to start from.
    assert relaxed.source is not None and pending.source is not None
    assert relaxed.source[0] == "relaxation" and UUID(relaxed.source[1]) in project.document.jobs
    assert pending.source[0] == "muon_site" and UUID(pending.source[1]) in project.document.sites


def test_uep_minima_come_through_cartesian_into_the_host_cell(tmp_path: Path) -> None:
    project = muon_project(tmp_path)
    document, host = project.document, project.host
    _without_relaxations(project)
    document.sites.clear()
    job = Job(
        label="uep-host",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
        status=JobStatus.COMPLETED,
    )
    other_job = Job(
        label="uep-other",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
        status=JobStatus.COMPLETED,
    )
    unrelated = host_structure(label="Other", lattice=6.0)
    document.structures[unrelated.id] = unrelated
    for owner, source in ((other_job, unrelated.id), (job, host.id)):
        document.jobs[owner.id] = owner
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source",
            input_structure_ids=[source],
            parameters={"job_ids_by_label": {owner.label: str(owner.id)}},
        )
        document.calculations[definition.id] = definition
    cluster = {
        "cluster_index": 1,
        "size": 4,
        "representative_position_ang": [6.0, 0.8, 0.8],
        "minimum_energy_ev": 0.5,
    }
    for owner_job in (other_job, job):
        store_search(document, owner_job.id, results=[{}], grouping={"clusters": [cluster]})

    layer = discovered_sites_layer(document)

    assert layer.title == "UEP minima · uep-host"
    assert _positions(layer) == [(0.5, 0.2, 0.2)]
    assert layer.markers[0].kind == SurveyMarkerKind.UEP_MINIMUM
    assert layer.markers[0].weight == 4


def test_analysis_layers_label_sites_and_mark_the_pinned_workspace(tmp_path: Path) -> None:
    project = muon_project(tmp_path)
    document = project.document
    set_analysis_workspaces(
        document,
        [
            _analysis_workspace(uuid4(), workspace_id=_OLD_ANALYSIS_WS_ID, name="Old host"),
            _analysis_workspace(project.host.id),
        ],
    )
    store_muon_sites_summary_snapshot(
        document,
        "positive_muon",
        {"workspace_id": _ANALYSIS_WS_ID, "host_structure_id": str(project.host.id)},
    )

    site = StoppingSite(workspace_id=UUID(_ANALYSIS_WS_ID), cluster_index=2)
    document.stopping_sites[site.id] = site

    # The other host's workspace is left out; the pinned one is marked.
    (layer,) = project_survey._analysis_layers(document, project.host)

    assert layer.title == "Mu+ 2x2x2 (pinned)"
    assert [marker.label for marker in layer.markers] == ["3c", "Site 2"]
    assert _positions(layer)[1] == (0.2, 0.5, 0.75)
    assert layer.markers[0].weight == 3
    assert [marker.source for marker in layer.markers] == [None, ("stopping_site", str(site.id))]


def test_discovered_sites_prefer_the_pinned_summary_then_the_most_refined_stage(
    tmp_path: Path,
) -> None:
    project = muon_project(tmp_path)
    document = project.document

    assert discovered_sites_layer(document).stage_key == "muon_relaxations"

    set_analysis_workspaces(document, [_analysis_workspace(project.host.id)])
    assert discovered_sites_layer(document).stage_key == "muon_analysis"

    pin_muon_sites(
        document,
        project.host.id,
        "positive_muon",
        [{"cluster_index": 1, "fractional_position": [0.5, 0.25, 0.25], "wyckoff_label": "3c"}],
    )
    pinned = discovered_sites_layer(document)
    assert pinned == pinned_sites_layer(document)
    assert pinned.title == "Pinned muon sites"
    assert [marker.label for marker in pinned.markers] == ["3c"]


def test_pinned_sites_follow_the_tables_order_and_skip_another_hosts_pin(
    tmp_path: Path,
) -> None:
    project = muon_project(tmp_path)
    document = project.document
    pin_muon_sites(
        document,
        project.host.id,
        "muonium",
        [{"cluster_index": 4, "fractional_position": [0.1, 0.2, 0.3], "relative_energy_ev": 0.0}],
    )
    pin_muon_sites(
        document,
        project.host.id,
        "positive_muon",
        [
            {
                "cluster_index": 2,
                "fractional_position": [0.5, 0.25, 0.25],
                "wyckoff_label": "3c",
                "relative_energy_ev": 0.0,
            },
            {
                "cluster_index": 1,
                "fractional_position": [1.25, 0.5, 0.5],
                "relative_energy_ev": 0.2,
            },
        ],
    )

    layer = pinned_sites_layer(document)

    assert [marker.label for marker in layer.markers] == ["3c", "Site 2", "Site 1"]
    assert [marker.detail for marker in layer.markers] == [
        "Site 1 · positive muon · 3c · +0.000 eV",
        "Site 2 · positive muon · +0.200 eV",
        "Site 1 · muonium · +0.000 eV",
    ]
    assert _positions(layer)[1] == (0.25, 0.5, 0.5)

    document.project.muon_sites_summary["muonium"]["host_structure_id"] = str(uuid4())
    assert len(pinned_sites_layer(document).markers) == 2


def test_a_generated_uep_candidate_reads_as_a_uep_site(tmp_path) -> None:
    assert project_survey.generation_method_label("uep_cluster") == "UEP site"
    assert project_survey.generation_method_label("uep_batch_cluster") == "UEP site"
    assert project_survey.generation_method_label("random") == "random"
    assert project_survey.generation_method_label(None) == "unknown method"
    assert project_survey.generation_method_label("transition_state") == "transition state"
    assert project_survey.generation_method_label("symmetry_locus") == "symmetry locus"
    assert project_survey.generation_method_label("neb_peak") == "NEB peak"
    assert project_survey.generation_method_label("ridge_nudge") == "nudged from ridge"


def test_transition_state_candidates_use_diamond_markers_and_skip_relaxation_layers(
    tmp_path: Path,
) -> None:
    from mufinder.services.project_survey import SurveyMarkerKind
    from mufinder.services.stopping_sites import create_transition_state_site

    project = muon_project(tmp_path)
    document = project.document
    create_transition_state_site(document, (0.5, 0.25, 0.25), label="ts_1", origin="neb_peak")

    layers = project_survey._candidate_layers(document, project.host)
    ts_markers = [
        marker
        for layer in layers
        for marker in layer.markers
        if marker.kind is SurveyMarkerKind.TRANSITION_STATE
    ]
    assert len(ts_markers) == 1
    assert ts_markers[0].shape == "diamond"
    assert ts_markers[0].color_role == "transition_state_marker"
    assert ts_markers[0].detail.startswith("ts_1")
