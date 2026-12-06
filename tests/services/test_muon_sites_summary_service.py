"""Behaviour tests for the pinned Muon Sites summary and the sources it selects."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import JobStatus
from mufinder.services.muon_sites_summary import (
    ENERGY_BARRIERS_SCOPE,
    NO_PINNED_SITES_NOTICE,
    QUANTUM_CORRECTIONS_SCOPE,
    analysis_workspace_created_record,
    build_muon_sites_summary_snapshot,
    grouping_method_text,
    grouping_symmetry_text,
    muon_sites_summary_empty_state,
    muon_sites_summary_empty_states,
    relaxed_site_grouping,
    relaxed_sites_grouped_record,
    summary_export_header_lines,
    downstream_site_scope,
    has_pinned_sites,
    pinned_muon_sites,
    pinned_sites_by_representative,
    pinned_source_selection,
    relaxed_site_names,
    set_show_every_relaxed_site,
    show_every_relaxed_site,
    store_muon_sites_summary_snapshot,
    validated_muon_sites_summary_snapshot,
)
from mufinder.services.analysis_workspaces import (
    analysis_workspaces,
    find_analysis_workspace,
    set_analysis_workspaces,
)
from mufinder.services.project_service import ProjectService
from mufinder.services.source_candidates import eligible_quantum_source_candidates
from tests.support.muon_sites import (
    MUONIUM_RELAXATION_CALC_TYPE,
    ClusterSpec,
    add_relaxed_muon_site,
    clustered_workspace,
    relaxation_job_id,
    store_workspaces,
    two_site_project,
)
from tests.support.structures import host_structure
from tests.support.symmetry_hosts import cof2_host


@pytest.fixture
def project(tmp_path: Path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "pins.mufinder", "Pins")
    host = host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    return service, doc, host


def _pin(doc, workspace) -> dict:
    if find_analysis_workspace(doc, workspace["id"]) is None:
        set_analysis_workspaces(doc, [*analysis_workspaces(doc), workspace])
    snapshot = build_muon_sites_summary_snapshot(workspace)
    assert snapshot is not None
    store_muon_sites_summary_snapshot(doc, str(snapshot["charge_state"]), snapshot)
    return snapshot


# --- snapshots ----------------------------------------------------------------


def test_a_pin_names_its_analysis_and_reads_its_sites_from_the_records(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)

    stored = _pin(doc, workspace)
    snapshot = validated_muon_sites_summary_snapshot(doc, POSITIVE_MUON_CHARGE_STATE)

    assert "sites" not in stored
    assert set(doc.project.muon_sites_summary[POSITIVE_MUON_CHARGE_STATE]) == {
        "charge_state",
        "workspace_id",
        "workspace_name",
        "host_structure_id",
        "grouping",
    }
    assert snapshot is not None
    assert [site["cluster_index"] for site in snapshot["sites"]] == [1, 2]
    assert [site["representative_job_id"] for site in snapshot["sites"]] == [
        str(relaxation_job_id(doc, low_a)),
        str(relaxation_job_id(doc, high)),
    ]
    assert [site["wyckoff_label"] for site in snapshot["sites"]] == ["8c", "4b"]


def test_snapshot_needs_a_host_and_clusters(project) -> None:
    _service, _doc, host = project
    workspace = clustered_workspace(host, [])
    assert build_muon_sites_summary_snapshot(workspace) is None
    workspace = clustered_workspace(host, [ClusterSpec(1, uuid4())])
    workspace["host_structure_id"] = ""
    assert build_muon_sites_summary_snapshot(workspace) is None


def test_validated_snapshot_hides_a_pin_for_another_host(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    assert validated_muon_sites_summary_snapshot(doc, POSITIVE_MUON_CHARGE_STATE) is not None

    doc.project.host_structure_id = uuid4()

    assert validated_muon_sites_summary_snapshot(doc, POSITIVE_MUON_CHARGE_STATE) is None
    assert pinned_muon_sites(doc, POSITIVE_MUON_CHARGE_STATE) == []


def test_unpinning_removes_the_snapshot(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)

    store_muon_sites_summary_snapshot(doc, POSITIVE_MUON_CHARGE_STATE, None)

    assert doc.project.muon_sites_summary == {}


# --- resolving pinned sites --------------------------------------------------


def test_pinned_sites_resolve_to_their_representative_relaxed_sites(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)

    selection = pinned_source_selection(doc)

    assert selection.pinned_charge_states == (POSITIVE_MUON_CHARGE_STATE,)
    assert selection.keys() == [str(low_a.id), str(high.id)]
    assert selection.labels_by_key() == {
        str(low_a.id): "8c · cluster 1",
        str(high.id): "4b · cluster 2",
    }
    assert selection.unresolved == ()


def test_a_pinned_site_whose_relaxation_was_reset_is_unresolved(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    doc.jobs[relaxation_job_id(doc, high)].status = JobStatus.DEFINED

    selection = pinned_source_selection(doc)

    assert selection.keys() == [str(low_a.id)]
    assert [site.cluster_index for site in selection.unresolved] == [2]
    scope = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE)
    assert "1 pinned site is no longer an eligible relaxed site (its relaxation was" in scope.notice


def test_two_unresolved_pinned_sites_read_in_the_plural(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    doc.jobs[relaxation_job_id(doc, high)].status = JobStatus.DEFINED
    doc.jobs[relaxation_job_id(doc, low_a)].status = JobStatus.DEFINED

    notice = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE).notice

    assert (
        "are no longer eligible relaxed sites (their relaxations were started again or removed)"
        in notice
    )


def test_the_pinned_sites_follow_the_analysis_s_current_grouping(project) -> None:
    _service, doc, host = project
    low_a, low_b, _high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)

    # Regrouped as one site whose representative is ``low_b``.
    regrouped = clustered_workspace(
        host, [ClusterSpec(1, relaxation_job_id(doc, low_b), (0.25, 0.25, 0.25), 0.0, "8c")]
    )
    workspace["clustering"] = regrouped["clustering"]
    store_workspaces(doc, workspace)

    assert [site.representative_job_id for site in pinned_muon_sites(doc, "positive_muon")] == [
        relaxation_job_id(doc, low_b)
    ]
    assert pinned_source_selection(doc).keys() == [str(low_b.id)]
    assert str(low_a.id) not in pinned_source_selection(doc).keys()


def test_a_pin_whose_analysis_is_gone_shows_no_sites(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)

    store_workspaces(doc)

    assert doc.project.muon_sites_summary == {}
    assert pinned_source_selection(doc).sources == ()
    assert validated_muon_sites_summary_snapshot(doc, POSITIVE_MUON_CHARGE_STATE) is None


def test_a_pin_only_resolves_sites_of_its_own_charge_state(project) -> None:
    _service, doc, host = project
    muonium = add_relaxed_muon_site(doc, label="mu0", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE)
    workspace = clustered_workspace(host, [ClusterSpec(1, relaxation_job_id(doc, muonium))])
    _pin(doc, workspace)  # Pinned as a positive-muon analysis.

    selection = pinned_source_selection(doc)

    assert selection.sources == ()
    assert len(selection.unresolved) == 1


# --- downstream scope --------------------------------------------------------


def test_downstream_scope_lists_pinned_sites_then_tracked_ones(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    candidates = eligible_quantum_source_candidates(doc)

    scope = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE, candidates)

    assert not scope.show_every_site
    assert scope.notice == ""
    assert [c.key for c in scope.scoped_candidates(candidates)] == [str(low_a.id), str(high.id)]
    assert [c.key for c in scope.scoped_candidates(candidates, keep_keys=[str(low_b.id)])] == [
        str(low_a.id),
        str(high.id),
        str(low_b.id),
    ]
    assert scope.pinned_label(str(high.id)) == "4b · cluster 2"
    assert scope.pinned_label(str(low_b.id)) == ""


def test_a_relaxed_site_is_named_by_its_muon_sites_name_else_its_own_label(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)
    candidates = eligible_quantum_source_candidates(doc)
    by_key = {candidate.key: candidate for candidate in candidates}
    scope = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE, candidates)

    assert relaxed_site_names(doc) == {
        str(low_a.id): "8c · cluster 1",
        str(low_b.id): "low_b",
        str(high.id): "4b · cluster 2",
    }
    assert relaxed_site_names(doc, hop=True)[str(high.id)] == "4b · site 2"
    assert scope.site_name(by_key[str(high.id)]) == "4b · cluster 2"
    assert scope.hop_site_name(by_key[str(high.id)]) == "4b · site 2"
    assert scope.site_name(by_key[str(low_b.id)]) == "low_b"

    # A page showing every relaxed site lists them by their own labels; the names the
    # Journal writes with stay the Muon Sites names.
    set_show_every_relaxed_site(doc, QUANTUM_CORRECTIONS_SCOPE, True)
    every = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE, candidates)
    assert every.site_name(by_key[str(high.id)]) == "high"
    assert relaxed_site_names(doc)[str(high.id)] == "4b · cluster 2"


def test_show_every_relaxed_site_lists_every_eligible_site(project) -> None:
    _service, doc, host = project
    two_site_project(doc, host)
    candidates = eligible_quantum_source_candidates(doc)
    set_show_every_relaxed_site(doc, QUANTUM_CORRECTIONS_SCOPE, True)

    scope = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE, candidates)

    assert scope.show_every_site
    assert scope.scoped_candidates(candidates) == candidates
    assert scope.pinned_label(candidates[0].key) == ""
    # The choice is per workflow.
    assert not show_every_relaxed_site(doc, ENERGY_BARRIERS_SCOPE)


def test_no_pin_lists_nothing_and_says_so(project) -> None:
    _service, doc, host = project
    two_site_project(doc, host)
    candidates = eligible_quantum_source_candidates(doc)

    scope = downstream_site_scope(doc, QUANTUM_CORRECTIONS_SCOPE, candidates)

    assert scope.scoped_candidates(candidates) == []
    assert scope.notice == NO_PINNED_SITES_NOTICE


def test_a_charge_state_without_a_pin_is_named_in_the_notice(project) -> None:
    _service, doc, host = project
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    add_relaxed_muon_site(doc, label="mu0", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE)
    _pin(doc, workspace)

    scope = downstream_site_scope(doc, ENERGY_BARRIERS_SCOPE)

    assert "No muonium sites are pinned" in scope.notice


def test_pinned_sites_are_keyed_by_workspace_and_representative_job(project) -> None:
    _service, doc, host = project
    low_a, _low_b, high, workspace = two_site_project(doc, host)
    muonium = add_relaxed_muon_site(doc, label="mu0", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE)
    mu_workspace = clustered_workspace(
        host, [ClusterSpec(1, relaxation_job_id(doc, muonium))], charge_state=MUONIUM_CHARGE_STATE
    )
    assert not has_pinned_sites(doc)
    _pin(doc, workspace)
    _pin(doc, mu_workspace)

    pinned = pinned_sites_by_representative(doc)

    assert has_pinned_sites(doc)
    assert list(pinned) == [
        (workspace["id"], relaxation_job_id(doc, low_a)),
        (workspace["id"], relaxation_job_id(doc, high)),
        (mu_workspace["id"], relaxation_job_id(doc, muonium)),
    ]
    assert pinned[(mu_workspace["id"], relaxation_job_id(doc, muonium))].label == "Cluster 1"


def test_show_every_relaxed_site_survives_save_and_reload(project) -> None:
    service, doc, _host = project
    set_show_every_relaxed_site(doc, ENERGY_BARRIERS_SCOPE, True)

    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    assert show_every_relaxed_site(reloaded, ENERGY_BARRIERS_SCOPE)
    assert not show_every_relaxed_site(reloaded, QUANTUM_CORRECTIONS_SCOPE)


# --- grouping parameters ----------------------------------------------------------


def _grouped_workspace(doc, host) -> dict:
    _low_a, _low_b, _high, workspace = two_site_project(doc, host)
    workspace["clustering"].update(
        {
            "method": "connected",
            "connected_tolerance_ang": 0.25,
            "hierarchical_t": 0.3,
            "kmeans_k": 4,
            "wyckoff_match_tolerance_ang": 0.2,
        }
    )
    workspace["clustering"]["result"]["cluster_labels"] = [0, 0, 1]
    return workspace


def test_the_snapshot_keeps_the_grouping_method_tolerances_and_space_group(project) -> None:
    _service, doc, _host = project
    host = cof2_host()
    workspace = _grouped_workspace(doc, host)

    snapshot = build_muon_sites_summary_snapshot(workspace, host)

    assert snapshot is not None
    assert snapshot["grouping"] == {
        "method": "connected",
        "connected_tolerance_ang": 0.25,
        "wyckoff_match_tolerance_ang": 0.2,
        "symmetry_tolerance_ang": 1e-3,
        "space_group_symbol": "P4_2/mnm",
        "space_group_number": 136,
        "symmetry_operation_count": 16,
    }
    assert grouping_method_text(snapshot["grouping"]) == (
        "Connected components within 0.25 Å, Wyckoff tolerance 0.2 Å"
    )
    assert grouping_symmetry_text(snapshot["grouping"]) == "P4₂/mnm (16 ops), tolerance 0.001 Å"
    assert summary_export_header_lines(snapshot) == [
        "Muon sites pinned from the MuFinder analysis 'Analysis'",
        "Grouping: Connected components within 0.25 Å, Wyckoff tolerance 0.2 Å",
        "Symmetry: P4_2/mnm (16 ops), tolerance 0.001 Å",
    ]


def test_a_snapshot_pinned_without_grouping_parameters_exports_only_its_source() -> None:
    assert summary_export_header_lines({"workspace_name": "Old"}) == [
        "Muon sites pinned from the MuFinder analysis 'Old'"
    ]


def test_workspace_creation_and_grouping_records_carry_the_parameters(project) -> None:
    _service, doc, _host = project
    host = cof2_host()
    workspace = _grouped_workspace(doc, host)

    created = analysis_workspace_created_record(workspace)
    grouped = relaxed_sites_grouped_record(workspace, host)

    assert created.action == "create_analysis_workspace"
    assert created.parameters["relaxation_count"] == 2
    assert created.parameters["charge_state_label"] == "positive muon"
    assert grouped is not None
    assert grouped.action == "sites_grouped"
    assert grouped.parameters["site_count"] == 3
    assert grouped.parameters["distinct_site_count"] == 2
    assert grouped.parameters["charge_state_label"] == "positive muon"
    energies = [site["relative_energy_ev"] for site in grouped.parameters["sites"]]
    assert energies == sorted(energies)
    assert len(energies) == 2
    assert (
        grouped.parameters["input_fingerprint"]
        == (relaxed_sites_grouped_record(workspace, host).parameters["input_fingerprint"])
    )
    assert grouped.parameters["grouping_summary"] == (
        "Connected components within 0.25 Å, Wyckoff tolerance 0.2 Å, "
        "P4₂/mnm (16 ops), tolerance 0.001 Å"
    )
    assert relaxed_sites_grouped_record({"name": "Empty"}, host) is None

    # A relaxation run again changes the sites, so the same grouping is a new finding.
    cluster = workspace["clustering"]["result"]["clusters"][-1]
    cluster["minimum_relative_energy_ev"] = 0.123
    assert (
        relaxed_sites_grouped_record(workspace, host).parameters["input_fingerprint"]
        != (grouped.parameters["input_fingerprint"])
    )


def test_a_grouping_recorded_when_applied_is_kept_when_the_host_changes_later(project) -> None:
    _service, doc, _host = project
    host = cof2_host()
    workspace = _grouped_workspace(doc, host)
    workspace["clustering"]["grouping"] = relaxed_site_grouping(workspace["clustering"], host)

    snapshot = build_muon_sites_summary_snapshot(workspace, cof2_host(cobalt_label="Xx"))

    assert snapshot is not None
    assert snapshot["grouping"]["space_group_symbol"] == "P4_2/mnm"


def test_empty_state_tracks_generation_relaxations_and_analysis_per_charge_state(project) -> None:
    from mufinder.domain.models import CalculationRun, Job, MuonSite, Result, Structure
    from tests.support.muon_sites import bind_muon_relaxation_row

    service, doc, host = project

    # No project or no starts on active host -> Generation.
    no_doc = muon_sites_summary_empty_state(None, POSITIVE_MUON_CHARGE_STATE)
    assert no_doc.route == "muon_candidates"
    assert no_doc.button_label == "Go to Generation →"

    for state in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        empty = muon_sites_summary_empty_state(doc, state)
        assert empty.route == "muon_candidates"
        assert empty.button_label == "Go to Generation →"
        assert "Muon Sites > Generation" in empty.placeholder

    # Adding a generated start on the active host advances both cards to Relaxations.
    start = MuonSite(
        label="Start 1",
        status="generated",
        source_structure_id=host.id,
        initial_fractional_position=(0.25, 0.25, 0.25),
    )
    doc.sites[start.id] = start
    for state in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        empty = muon_sites_summary_empty_state(doc, state)
        assert empty.route == "muon_relaxations"
        assert empty.button_label == "Go to Relaxations →"
        assert "Muon Sites > Relaxations" in empty.placeholder

    # Completing a usable positive-muon relaxation bound on the active host advances only Positive muon.
    relaxed = add_relaxed_muon_site(doc, label="pos_1", total_energy=-100.0)
    relaxed.source_structure_id = host.id
    bind_muon_relaxation_row(
        doc, relaxed, doc.jobs[relaxation_job_id(doc, relaxed)], POSITIVE_MUON_CHARGE_STATE
    )
    pos_empty = muon_sites_summary_empty_state(doc, POSITIVE_MUON_CHARGE_STATE)
    mu_empty = muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE)
    assert pos_empty.route == "muon_analysis"
    assert pos_empty.button_label == "Go to Analysis →"
    assert "Muon Sites > Analysis" in pos_empty.placeholder
    assert "'Pin to summary'" in pos_empty.placeholder
    assert mu_empty.route == "muon_relaxations"
    assert mu_empty.button_label == "Go to Relaxations →"

    # A completed muonium job without a usable derived relaxed structure stays on Relaxations.
    mu_job = Job(
        label="relax-mu",
        calc_type=MUONIUM_RELAXATION_CALC_TYPE,
        status=JobStatus.COMPLETED,
    )
    doc.jobs[mu_job.id] = mu_job
    mu_run = CalculationRun(job_id=mu_job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    mu_result = Result(calculation_run_id=mu_run.id, result_type=mu_job.calc_type, data={})
    mu_run.result_id = mu_result.id
    doc.runs[mu_run.id] = mu_run
    doc.results[mu_result.id] = mu_result
    bind_muon_relaxation_row(doc, start, mu_job, MUONIUM_CHARGE_STATE)
    assert muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE).route == "muon_relaxations"

    # Attaching a usable relaxed structure with H:mu advances Muonium to Analysis.
    mu_relaxed = Structure(
        label="mu relaxed",
        origin="muon_relaxation",
        lattice_vectors=host.lattice_vectors,
        species=[*host.species, "H:mu"],
        fractional_positions=[*host.fractional_positions, (0.5, 0.25, 0.25)],
    )
    doc.structures[mu_relaxed.id] = mu_relaxed
    mu_result.derived_structure_ids = [mu_relaxed.id]
    assert muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE).route == "muon_analysis"

    # An unconverged relaxation does not advance to Analysis.
    doc.runs[relaxed.relaxation_run_id].convergence_achieved = False
    assert muon_sites_summary_empty_state(doc, POSITIVE_MUON_CHARGE_STATE).route == (
        "muon_relaxations"
    )
    doc.runs[relaxed.relaxation_run_id].convergence_achieved = True

    # Switching to a fresh host resets both cards back to Generation.
    other_host = host_structure(label="Other")
    service.add_structure(doc, other_host)
    doc.project.host_structure_id = other_host.id
    for state in (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE):
        empty = muon_sites_summary_empty_state(doc, state)
        assert empty.route == "muon_candidates"
        assert empty.button_label == "Go to Generation →"


def test_empty_states_stops_early_after_first_usable_relaxation(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.services import muon_sites_summary as summary_module
    from tests.support.muon_sites import bind_muon_relaxation_row

    _service, doc, host = project
    for idx in range(5):
        site = add_relaxed_muon_site(doc, label=f"pos_{idx}", total_energy=-100.0 + idx)
        site.source_structure_id = host.id
        bind_muon_relaxation_row(
            doc, site, doc.jobs[relaxation_job_id(doc, site)], POSITIVE_MUON_CHARGE_STATE
        )

    calls = 0
    original = summary_module.host_muon_position_from_relaxed_structure

    def counted(structure, entry):
        nonlocal calls
        calls += 1
        return original(structure, entry)

    monkeypatch.setattr(summary_module, "host_muon_position_from_relaxed_structure", counted)

    states = muon_sites_summary_empty_states(doc, (POSITIVE_MUON_CHARGE_STATE,))
    assert states[POSITIVE_MUON_CHARGE_STATE].route == "muon_analysis"
    assert calls == 1
    assert muon_sites_summary_empty_states(doc, ()) == {}
