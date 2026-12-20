"""Behaviour tests for the pinned Muon Sites summary and the sources it selects."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    muon_charge_state_prefix,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.services.job_paths import conflicting_relaxation_outputs
from mufinder.services.job_results import latest_runs_by_job, total_energy_for_job
from mufinder.services.muon_sites_summary import (
    analysis_workspace_created_record,
    build_muon_sites_summary_snapshot,
    grouping_method_text,
    grouping_symmetry_text,
    muon_sites_summary_empty_state,
    muon_sites_summary_empty_states,
    relaxed_site_grouping,
    relaxed_sites_grouped_record,
    summary_export_header_lines,
    has_pinned_sites,
    pinned_muon_sites,
    pinned_sites_by_representative,
    pinned_source_selection,
    relaxed_site_names,
    store_muon_sites_summary_snapshot,
    validated_muon_sites_summary_snapshot,
)
from mufinder.services.analysis_workspaces import (
    analysis_workspaces,
    find_analysis_workspace,
    set_analysis_workspaces,
)
from mufinder.services.project_summary import muon_relaxation_row_jobs
from mufinder.services.source_candidates import completed_muon_relaxation_sources
from tests.support.muon_sites import (
    host_project,
    MUONIUM_RELAXATION_CALC_TYPE,
    POSITIVE_RELAXATION_CALC_TYPE,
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
    return host_project(tmp_path, "Pins")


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


# --- site record naming ------------------------------------------------------


def test_a_relaxed_site_is_named_by_its_site_record_else_its_own_label(project) -> None:
    _service, doc, host = project
    low_a, low_b, high, workspace = two_site_project(doc, host)
    _pin(doc, workspace)

    # The Site catalogue's record name, else the site's own label.
    assert relaxed_site_names(doc) == {
        str(low_a.id): "8c · site 1",
        str(low_b.id): "low_b",
        str(high.id): "4b · site 2",
    }
    assert relaxed_site_names(doc, hop=True) == relaxed_site_names(doc)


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

    # A mapped row with no finished job stays on Relaxations even with a result.
    mu_job.status = JobStatus.DEFINED
    assert muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE).route == "muon_relaxations"
    mu_job.status = JobStatus.COMPLETED

    # A stored host position is sufficient when the structure lacks a muon marker.
    mu_result.derived_structure_ids = [host.id]
    assert muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE).route == "muon_relaxations"
    mu_result.data["muon_final_fractional_position_host"] = [0.5, 0.25, 0.25]
    assert muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE).route == "muon_analysis"

    # A retry without a result supersedes the usable result of the earlier attempt.
    retry = CalculationRun(job_id=mu_job.id, run_index=mu_run.run_index + 1)
    doc.runs[retry.id] = retry
    assert muon_sites_summary_empty_state(doc, MUONIUM_CHARGE_STATE).route == "muon_relaxations"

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


def _register_completed_relaxation_rows(
    service,
    doc,
    host,
    specs: list[tuple[str, str, str, datetime, datetime | None, bool]],
) -> None:
    """Create completed relaxation rows and bind them in one host definition."""

    rows: list[dict[str, object]] = []
    job_ids_by_label: dict[str, str] = {}
    for idx, (label, charge_state, output_file, created_at, submitted_at, converged) in enumerate(
        specs
    ):
        calc_type = (
            MUONIUM_RELAXATION_CALC_TYPE
            if charge_state == MUONIUM_CHARGE_STATE
            else POSITIVE_RELAXATION_CALC_TYPE
        )
        site = add_relaxed_muon_site(
            doc, label=label, charge_calc_type=calc_type, total_energy=-100.0 + idx
        )
        site.source_structure_id = host.id
        job = doc.jobs[relaxation_job_id(doc, site)]
        job.created_at = created_at
        job.submitted_at = submitted_at
        run = doc.runs[site.relaxation_run_id]
        run.convergence_achieved = converged
        assert run.result_id is not None
        result = doc.results[run.result_id]
        result.data["muon_final_fractional_position_host"] = [0.25, 0.25, 0.25]
        result.output_files = [output_file]
        rows.append(
            {
                "site_id": str(site.id),
                "label": site.label,
                "initial_fractional_position": list(site.initial_fractional_position),
                "charge_state": charge_state,
            }
        )
        job_ids_by_label[f"{muon_charge_state_prefix(charge_state)}:{site.label}"] = str(job.id)
    service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters={"rows": rows},
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label=job_ids_by_label,
    )


def _analysis_sources_for_host(doc) -> list:
    host_id = doc.project.host_structure_id
    rows = [
        row
        for definition in doc.calculations.values()
        if definition.workflow_stage == WorkflowStage.MUON_RELAXATION
        and host_id in definition.input_structure_ids
        for row in muon_relaxation_row_jobs(doc, definition)
    ]
    latest = latest_runs_by_job(doc)
    return completed_muon_relaxation_sources(
        doc,
        rows,
        run_for_job=latest.get,
        total_energy_for_job=lambda job_id: total_energy_for_job(doc, job_id),
    )


@pytest.mark.parametrize(
    (
        "second_output",
        "first_offset_s",
        "second_offset_s",
        "submitted_offsets",
        "second_converged",
        "expected_route",
        "expected_sources",
        "expected_conflicts",
    ),
    [
        pytest.param(
            "files/shared/seed.castep",
            0,
            0,
            (None, None),
            True,
            "muon_relaxations",
            0,
            1,
            id="tied-created-at-shared-output",
        ),
        pytest.param(
            "files/shared/seed.castep",
            0,
            10,
            (20, 20),
            True,
            "muon_relaxations",
            0,
            1,
            id="tied-submitted-at-shared-output",
        ),
        pytest.param(
            "files/shared/seed.castep",
            0,
            10,
            (None, None),
            True,
            "muon_analysis",
            1,
            1,
            id="newer-owner-shared-output",
        ),
        pytest.param(
            "files/shared/seed.castep",
            0,
            10,
            (None, None),
            False,
            "muon_relaxations",
            0,
            1,
            id="newer-owner-unconverged-excludes-older",
        ),
        pytest.param(
            "files/other/seed.castep",
            0,
            0,
            (None, None),
            True,
            "muon_analysis",
            2,
            0,
            id="independent-outputs",
        ),
    ],
)
def test_empty_state_respects_conflicting_relaxation_outputs_after_reload(
    project,
    second_output: str,
    first_offset_s: int,
    second_offset_s: int,
    submitted_offsets: tuple[int | None, int | None],
    second_converged: bool,
    expected_route: str,
    expected_sources: int,
    expected_conflicts: int,
) -> None:
    service, doc, host = project
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    _register_completed_relaxation_rows(
        service,
        doc,
        host,
        [
            (
                "site_a",
                POSITIVE_MUON_CHARGE_STATE,
                "files/shared/seed.castep",
                base + timedelta(seconds=first_offset_s),
                None
                if submitted_offsets[0] is None
                else base + timedelta(seconds=submitted_offsets[0]),
                True,
            ),
            (
                "site_b",
                POSITIVE_MUON_CHARGE_STATE,
                second_output,
                base + timedelta(seconds=second_offset_s),
                None
                if submitted_offsets[1] is None
                else base + timedelta(seconds=submitted_offsets[1]),
                second_converged,
            ),
        ],
    )
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    assert len(conflicting_relaxation_outputs(reloaded)) == expected_conflicts
    assert len(_analysis_sources_for_host(reloaded)) == expected_sources
    empty = muon_sites_summary_empty_state(reloaded, POSITIVE_MUON_CHARGE_STATE)
    assert empty.route == expected_route


@pytest.mark.parametrize(
    ("conflicted_charge", "eligible_charge"),
    [
        (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
        (MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE),
    ],
)
def test_empty_states_applies_output_conflicts_independently_per_charge_state(
    project, conflicted_charge: str, eligible_charge: str
) -> None:
    service, doc, host = project
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    _register_completed_relaxation_rows(
        service,
        doc,
        host,
        [
            ("conf_a", conflicted_charge, "files/shared/seed.castep", base, None, True),
            ("conf_b", conflicted_charge, "files/shared/seed.castep", base, None, True),
            ("ok_site", eligible_charge, "files/unique/seed.castep", base, None, True),
        ],
    )
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    sources = _analysis_sources_for_host(reloaded)
    assert [source.charge_state for source in sources] == [eligible_charge]
    states = muon_sites_summary_empty_states(reloaded)
    assert states[conflicted_charge].route == "muon_relaxations"
    assert states[eligible_charge].route == "muon_analysis"


def test_empty_states_checks_output_conflicts_lazily_and_at_most_once(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.domain.models import MuonSite
    from mufinder.services import job_paths as job_paths_module
    from mufinder.services import muon_sites_summary as summary_module

    service, doc, host = project

    conflict_calls = 0
    latest_run_calls = 0
    site_by_run_calls = 0
    original_conflicts = job_paths_module.conflicting_relaxation_outputs
    original_latest_runs = latest_runs_by_job
    original_sites_by_run = summary_module._sites_by_relaxation_run_id

    def counted_conflicts(document, **kwargs):
        nonlocal conflict_calls
        conflict_calls += 1
        return original_conflicts(document, **kwargs)

    def counted_latest_runs(document):
        nonlocal latest_run_calls
        latest_run_calls += 1
        return original_latest_runs(document)

    def counted_sites_by_run(document):
        nonlocal site_by_run_calls
        site_by_run_calls += 1
        return original_sites_by_run(document)

    monkeypatch.setattr(summary_module, "conflicting_relaxation_outputs", counted_conflicts)
    monkeypatch.setattr(summary_module, "latest_runs_by_job", counted_latest_runs)
    monkeypatch.setattr(job_paths_module, "latest_runs_by_job", counted_latest_runs)
    monkeypatch.setattr(summary_module, "_sites_by_relaxation_run_id", counted_sites_by_run)

    # Without any completed candidate job, none of the lazy indexes run.
    start = MuonSite(
        label="staged_only",
        status="generated",
        source_structure_id=host.id,
        initial_fractional_position=(0.25, 0.25, 0.25),
    )
    doc.sites[start.id] = start
    no_completed = muon_sites_summary_empty_states(doc)
    assert no_completed[POSITIVE_MUON_CHARGE_STATE].route == "muon_relaxations"
    assert no_completed[MUONIUM_CHARGE_STATE].route == "muon_relaxations"
    assert conflict_calls == 0
    assert latest_run_calls == 0
    assert site_by_run_calls == 0

    # Rows excluded before run inspection (superseded or TS with site_id) avoid every index.
    sup_row, sup_map, sup_site = _add_completed_row_spec(
        doc,
        host,
        label="superseded_only",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        include_site_id=False,
    )
    sup_row["superseded_site_id"] = str(sup_site.id)
    ts_row, ts_map, _ts_site = _add_completed_row_spec(
        doc,
        host,
        label="ts_with_site_id",
        charge_state=MUONIUM_CHARGE_STATE,
        include_site_id=True,
        mark_transition_state=True,
    )
    service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters={"rows": [sup_row, ts_row]},
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label=dict([sup_map, ts_map]),
    )
    excluded_only = muon_sites_summary_empty_states(doc)
    assert excluded_only[POSITIVE_MUON_CHARGE_STATE].route == "muon_relaxations"
    assert excluded_only[MUONIUM_CHARGE_STATE].route == "muon_relaxations"
    assert conflict_calls == 0
    assert latest_run_calls == 0
    assert site_by_run_calls == 0

    # With multiple completed rows that all carry site_id, latest_runs and conflicts run once
    # and the site_by_run_id fallback is never built.
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    _register_completed_relaxation_rows(
        service,
        doc,
        host,
        [
            ("pos_a", POSITIVE_MUON_CHARGE_STATE, "files/shared/pos.castep", base, None, True),
            ("pos_b", POSITIVE_MUON_CHARGE_STATE, "files/shared/pos.castep", base, None, True),
            ("mu_a", MUONIUM_CHARGE_STATE, "files/shared/mu.castep", base, None, True),
            ("mu_b", MUONIUM_CHARGE_STATE, "files/shared/mu.castep", base, None, True),
            ("mu_ok", MUONIUM_CHARGE_STATE, "files/unique/mu_ok.castep", base, None, True),
        ],
    )
    states = muon_sites_summary_empty_states(doc)
    assert states[POSITIVE_MUON_CHARGE_STATE].route == "muon_relaxations"
    assert states[MUONIUM_CHARGE_STATE].route == "muon_analysis"
    assert conflict_calls == 1
    assert latest_run_calls == 1
    assert site_by_run_calls == 0

    # With multiple completed rows omitting site_id, site_by_run_id is built at most once.
    conflict_calls = 0
    latest_run_calls = 0
    site_by_run_calls = 0
    service2, doc2, host2 = host_project(doc.project_root.parent / "lazy_run_id", "LazyRunId")
    no_id_ts_a, map_a, _ = _add_completed_row_spec(
        doc2,
        host2,
        label="no_id_ts_a",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        include_site_id=False,
        mark_transition_state=True,
    )
    no_id_ts_b, map_b, _ = _add_completed_row_spec(
        doc2,
        host2,
        label="no_id_ts_b",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        include_site_id=False,
        mark_transition_state=True,
    )
    no_id_ok, map_ok, _ = _add_completed_row_spec(
        doc2,
        host2,
        label="no_id_ok",
        charge_state=MUONIUM_CHARGE_STATE,
        include_site_id=False,
    )
    service2.register_muon_relaxation_definition(
        doc2,
        input_structure_id=host2.id,
        parameters={"rows": [no_id_ts_a, no_id_ts_b, no_id_ok]},
        output_directory=doc2.project_root / "files" / "muon_relaxation",
        job_ids_by_label=dict([map_a, map_b, map_ok]),
    )
    no_id_states = muon_sites_summary_empty_states(doc2)
    assert no_id_states[POSITIVE_MUON_CHARGE_STATE].route == "muon_relaxations"
    assert no_id_states[MUONIUM_CHARGE_STATE].route == "muon_analysis"
    assert conflict_calls == 1
    assert latest_run_calls == 1
    assert site_by_run_calls == 1


def _add_completed_row_spec(
    doc,
    host,
    *,
    label: str,
    charge_state: str,
    include_site_id: bool = True,
    superseded_site_id: str | None = None,
    mark_transition_state: bool = False,
    transition_state_charge: str | None = None,
    result_data: dict[str, object] | None = None,
    derived_structure_id=None,
    bare_job_key: bool = False,
    job_calc_type_override: str | None = None,
) -> tuple[dict[str, object], tuple[str, str], object]:
    """Create a completed relaxation site/job/run/result and return ``(row, job_mapping, site)``."""
    from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge

    calc_type = job_calc_type_override or (
        MUONIUM_RELAXATION_CALC_TYPE
        if charge_state == MUONIUM_CHARGE_STATE
        else POSITIVE_RELAXATION_CALC_TYPE
    )
    site = add_relaxed_muon_site(doc, label=label, charge_calc_type=calc_type, total_energy=-100.0)
    site.source_structure_id = host.id
    if mark_transition_state:
        set_site_kind_for_charge(
            site, transition_state_charge or charge_state, SITE_KIND_TRANSITION_STATE
        )
    job = doc.jobs[relaxation_job_id(doc, site)]
    run = doc.runs[site.relaxation_run_id]
    assert run.result_id is not None
    result = doc.results[run.result_id]
    if derived_structure_id is not None:
        result.derived_structure_ids = [derived_structure_id]
    if result_data is not None:
        result.data = dict(result_data)
    row: dict[str, object] = {
        "label": site.label,
        "initial_fractional_position": list(site.initial_fractional_position),
        "charge_state": charge_state,
    }
    if include_site_id:
        row["site_id"] = str(site.id)
    if superseded_site_id is not None:
        row["superseded_site_id"] = superseded_site_id
    job_key = (
        site.label if bare_job_key else f"{muon_charge_state_prefix(charge_state)}:{site.label}"
    )
    return row, (job_key, str(job.id)), site


@pytest.mark.parametrize(
    "excluded_kind",
    [
        "transition_state_site_id",
        "transition_state_run_id_fallback",
        "superseded_row",
    ],
)
@pytest.mark.parametrize(
    ("excluded_charge", "eligible_charge"),
    [
        (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
        (MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE),
    ],
)
def test_empty_states_excludes_transition_states_and_superseded_rows_after_reload(
    project,
    excluded_kind: str,
    excluded_charge: str,
    eligible_charge: str,
) -> None:
    service, doc, host = project
    excluded_row, excluded_map, excluded_site = _add_completed_row_spec(
        doc,
        host,
        label="excluded_site",
        charge_state=excluded_charge,
        include_site_id=(excluded_kind == "transition_state_site_id"),
        mark_transition_state=(excluded_kind != "superseded_row"),
    )
    if excluded_kind == "superseded_row":
        excluded_row["superseded_site_id"] = str(excluded_site.id)
    eligible_row, eligible_map, _eligible_site = _add_completed_row_spec(
        doc,
        host,
        label="eligible_site",
        charge_state=eligible_charge,
    )
    service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters={"rows": [excluded_row, eligible_row]},
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label=dict([excluded_map, eligible_map]),
    )
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    sources = _analysis_sources_for_host(reloaded)
    assert [source.charge_state for source in sources] == [eligible_charge]
    states = muon_sites_summary_empty_states(reloaded)
    assert states[excluded_charge].route == "muon_relaxations"
    assert states[eligible_charge].route == "muon_analysis"


@pytest.mark.parametrize(
    "excluded_kind",
    [
        "transition_state_site_id",
        "transition_state_run_id_fallback",
        "superseded_row_without_host_sites",
    ],
)
def test_empty_states_keeps_has_starts_for_only_excluded_row_after_reload(
    project, excluded_kind: str
) -> None:
    service, doc, host = project
    excluded_row, excluded_map, excluded_site = _add_completed_row_spec(
        doc,
        host,
        label="only_excluded",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        include_site_id=(excluded_kind == "transition_state_site_id"),
        mark_transition_state=(excluded_kind != "superseded_row_without_host_sites"),
    )
    if excluded_kind == "superseded_row_without_host_sites":
        excluded_row["superseded_site_id"] = str(excluded_site.id)
        del doc.sites[excluded_site.id]
    service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters={"rows": [excluded_row]},
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label=dict([excluded_map]),
    )
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    assert _analysis_sources_for_host(reloaded) == []
    states = muon_sites_summary_empty_states(reloaded)
    assert states[POSITIVE_MUON_CHARGE_STATE].route == "muon_relaxations"
    assert states[MUONIUM_CHARGE_STATE].route == "muon_relaxations"


def test_empty_states_checks_per_charge_transition_state_and_job_charge_fallback_after_reload(
    project,
) -> None:
    from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
    from tests.support.muon_sites import (
        add_second_charge_state_relaxation,
        bind_muon_relaxation_row,
    )

    service, doc, host = project
    # One site relaxed in both charge states, marked transition state only for positive muon.
    site = add_relaxed_muon_site(doc, label="shared_site", total_energy=-100.0)
    site.source_structure_id = host.id
    set_site_kind_for_charge(site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
    bind_muon_relaxation_row(
        doc, site, doc.jobs[relaxation_job_id(doc, site)], POSITIVE_MUON_CHARGE_STATE
    )
    add_second_charge_state_relaxation(doc, site, charge_state=MUONIUM_CHARGE_STATE)

    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    assert [source.charge_state for source in _analysis_sources_for_host(reloaded)] == [
        MUONIUM_CHARGE_STATE
    ]
    states = muon_sites_summary_empty_states(reloaded)
    assert states[POSITIVE_MUON_CHARGE_STATE].route == "muon_relaxations"
    assert states[MUONIUM_CHARGE_STATE].route == "muon_analysis"

    # Legacy bare-label row whose job calc_type resolves to muonium (marked TS for muonium).
    service2, doc2, host2 = host_project(doc.project_root.parent / "legacy_charge", "LegacyCharge")
    legacy_row, legacy_map, _legacy_site = _add_completed_row_spec(
        doc2,
        host2,
        label="legacy_ts",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        mark_transition_state=True,
        transition_state_charge=MUONIUM_CHARGE_STATE,
        bare_job_key=True,
        job_calc_type_override=MUONIUM_RELAXATION_CALC_TYPE,
    )
    service2.register_muon_relaxation_definition(
        doc2,
        input_structure_id=host2.id,
        parameters={"rows": [legacy_row]},
        output_directory=doc2.project_root / "files" / "muon_relaxation",
        job_ids_by_label=dict([legacy_map]),
    )
    service2.save_project(doc2)
    reloaded2 = service2.load_project(doc2.project_root)

    assert _analysis_sources_for_host(reloaded2) == []
    assert (
        muon_sites_summary_empty_state(reloaded2, POSITIVE_MUON_CHARGE_STATE).route
        == "muon_relaxations"
    )


@pytest.mark.parametrize(
    ("result_data", "expected_route", "expected_sources", "expect_structure_fallback"),
    [
        pytest.param(
            {"muon_final_fractional_position_host_frame": [0.5, 0.25, 0.25]},
            "muon_analysis",
            1,
            False,
            id="host-frame-only",
        ),
        pytest.param(
            {
                "muon_final_fractional_position_host_frame": [0.5, 0.25, 0.25],
                "muon_final_fractional_position_host": "invalid",
            },
            "muon_analysis",
            1,
            False,
            id="host-frame-preferred-before-host",
        ),
        pytest.param(
            {
                "muon_final_fractional_position_host_frame": "invalid",
                "muon_final_fractional_position_host": [0.5, 0.25, 0.25],
            },
            "muon_analysis",
            1,
            False,
            id="host-fallback-when-host-frame-invalid",
        ),
        pytest.param(
            {
                "muon_final_fractional_position_host_frame": "invalid",
                "muon_final_fractional_position_host": "invalid",
            },
            "muon_relaxations",
            0,
            True,
            id="structure-fallback-when-both-payload-keys-invalid",
        ),
    ],
)
def test_empty_state_prefers_host_frame_fractional_position_after_reload(
    project,
    monkeypatch: pytest.MonkeyPatch,
    result_data: dict[str, object],
    expected_route: str,
    expected_sources: int,
    expect_structure_fallback: bool,
) -> None:
    from mufinder.services import muon_sites_summary as summary_module

    service, doc, host = project
    row, job_map, _site = _add_completed_row_spec(
        doc,
        host,
        label="host_frame_site",
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        result_data=result_data,
        derived_structure_id=host.id,
    )
    service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters={"rows": [row]},
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label=dict([job_map]),
    )
    service.save_project(doc)
    reloaded = service.load_project(doc.project_root)

    fallback_calls = 0
    original = summary_module.host_muon_position_from_relaxed_structure

    def counted_fallback(structure, entry):
        nonlocal fallback_calls
        fallback_calls += 1
        return original(structure, entry)

    monkeypatch.setattr(
        summary_module, "host_muon_position_from_relaxed_structure", counted_fallback
    )

    assert len(_analysis_sources_for_host(reloaded)) == expected_sources
    empty = muon_sites_summary_empty_state(reloaded, POSITIVE_MUON_CHARGE_STATE)
    assert empty.route == expected_route
    assert fallback_calls == (1 if expect_structure_fallback else 0)
