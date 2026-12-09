"""Tests for decoding persisted project payloads into domain records."""

from __future__ import annotations

from dataclasses import fields
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CONVERGED_DEFAULT_METHOD,
    GenerationRun,
    GenerationRunMove,
    MANUAL_DEFAULT_METHOD,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    Job,
    MagneticFieldRow,
    MuonSite,
    ProvenanceRecord,
    RelaxationAnalysisWorkspace,
    SavedMagneticStructure,
    SavedSample,
    StoppingSite,
    Structure,
)
from mufinder.persistence import project_codec
from mufinder.persistence.codec import to_jsonable
from mufinder.services.project_document import ProjectDocument


def _job_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": str(uuid4()),
        "workflow_stage": WorkflowStage.CONVERGENCE_CUTOFF.value,
        "status": JobStatus.DEFINED.value,
    }
    payload.update(overrides)
    return payload


def test_job_monitor_metadata_defaults_when_absent_from_payload() -> None:
    # Projects saved before the monitor-metadata fields existed must load with
    # None defaults; the decoder tolerates the missing keys.
    job = project_codec.job_from_dict(_job_payload())

    assert job.last_checked_at is None
    assert job.last_status_source is None
    assert job.last_status_message is None
    assert job.dismissed_at is None


def test_an_ended_job_reads_an_absent_or_unknown_end_reason_as_unknown() -> None:
    # A newer build may record a reason this one does not know.
    base = _job_payload(status="ended")

    assert project_codec.job_from_dict(base).end_reason == EndReason.UNKNOWN
    assert project_codec.job_from_dict({**base, "end_reason": "cosmic_ray"}).end_reason == (
        EndReason.UNKNOWN
    )
    assert (
        project_codec.job_from_dict({**base, "end_reason": "out_of_memory"}).end_reason
        == EndReason.OUT_OF_MEMORY
    )


def test_an_active_job_reads_an_unknown_activity_as_none() -> None:
    base = _job_payload(status="active")

    assert project_codec.job_from_dict({**base, "activity": "running"}).activity == (
        JobActivity.RUNNING
    )
    assert project_codec.job_from_dict({**base, "activity": "warming_up"}).activity is None
    assert project_codec.job_from_dict(base).activity is None


@pytest.mark.parametrize("status", ["defined", "completed", "ended"])
def test_only_an_active_job_keeps_an_activity(status: str) -> None:
    job = project_codec.job_from_dict(_job_payload(status=status, activity="running"))

    assert job.activity is None


@pytest.mark.parametrize("status", ["defined", "active", "completed"])
def test_only_an_ended_job_keeps_an_end_reason(status: str) -> None:
    job = project_codec.job_from_dict(_job_payload(status=status, end_reason="walltime"))

    assert job.end_reason is None


@pytest.mark.parametrize("status", ["paused", "running", None])
def test_a_job_state_this_build_does_not_know_refuses_to_load(status: object) -> None:
    payload = _job_payload(label="relax_1", status=status)

    with pytest.raises(ValueError, match="Job relax_1 has state .* saved by a newer version"):
        project_codec.job_from_dict(payload)


def test_a_run_state_this_build_does_not_know_refuses_to_load() -> None:
    payload = {"id": str(uuid4()), "status": "paused"}

    with pytest.raises(ValueError, match="Calculation run .* has state 'paused'.* newer version"):
        project_codec.run_from_dict(payload)


def test_a_run_saved_without_a_state_loads_as_defined() -> None:
    assert project_codec.run_from_dict({"id": str(uuid4())}).status == JobStatus.DEFINED


@pytest.mark.parametrize(
    ("raw", "expected"), [(4, 4), ("2", 2), (0, None), (-1, None), ("many", None), (None, None)]
)
def test_job_num_processes_keeps_only_positive_counts(raw: object, expected: int | None) -> None:
    assert project_codec.job_from_dict(_job_payload(num_processes=raw)).num_processes == expected


def test_job_round_trips_through_to_jsonable() -> None:
    job = Job(
        label="Roundtrip",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        status=JobStatus.ENDED,
        num_processes=8,
        end_reason=EndReason.WALLTIME,
    )

    decoded = project_codec.job_from_dict(to_jsonable(job))

    assert decoded == job


@pytest.mark.parametrize("activity", list(JobActivity))
def test_an_active_job_round_trips_with_its_activity(activity: JobActivity) -> None:
    job = Job(label="active", status=JobStatus.ACTIVE, activity=activity)

    assert project_codec.job_from_dict(to_jsonable(job)) == job


@pytest.mark.parametrize("reason", list(EndReason))
def test_an_ended_job_round_trips_with_its_end_reason(reason: EndReason) -> None:
    job = Job(label="ended", status=JobStatus.ENDED, end_reason=reason)

    assert project_codec.job_from_dict(to_jsonable(job)) == job


def test_site_from_dict_maps_legacy_candidate_status_and_energy_key() -> None:
    payload = {"id": str(uuid4()), "status": "candidate", "relative_energy_eV": -12.5}

    site = project_codec.site_from_dict(payload)

    assert site.status == "generated"
    assert site.total_energy_eV == pytest.approx(-12.5)


def test_site_from_dict_prefers_total_energy_key_and_defaults_blank_status() -> None:
    payload = {
        "id": str(uuid4()),
        "status": "",
        "total_energy_eV": -3.0,
        "relative_energy_eV": -9.0,
    }

    site = project_codec.site_from_dict(payload)

    assert site.status == "generated"
    assert site.total_energy_eV == pytest.approx(-3.0)


def test_relaxed_site_round_trips_both_positions_under_their_own_keys() -> None:
    site = MuonSite(
        label="Site 1",
        status="relaxed",
        initial_fractional_position=[0.1, 0.2, 0.3],
        initial_cartesian_position=[0.4, 0.8, 1.2],
        relaxed_fractional_position=[0.15, 0.25, 0.35],
    )

    payload = to_jsonable(site)

    assert payload["initial_fractional_position"] == [0.1, 0.2, 0.3]
    assert payload["initial_cartesian_position"] == [0.4, 0.8, 1.2]
    assert payload["relaxed_fractional_position"] == [0.15, 0.25, 0.35]
    assert "fractional_position" not in payload
    assert "cartesian_position" not in payload
    assert project_codec.site_from_dict(payload) == site


def test_site_round_trips_through_to_jsonable() -> None:
    site = MuonSite(
        label="Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        total_energy_eV=-1.0,
    )

    assert project_codec.site_from_dict(to_jsonable(site)) == site


def test_stopping_site_round_trips_through_to_jsonable() -> None:
    record = StoppingSite(
        name="Interstitial A",
        name_is_custom=True,
        charge_state="muonium",
        host_structure_id=uuid4(),
        fractional_position=[0.25, 0.5, 0.75],
        wyckoff_label="8c",
        multiplicity=8,
        relative_energy_ev=0.12,
        rank=2,
        origin_kind=STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
        workspace_id=uuid4(),
        cluster_index=3,
        grouping={"method": "connected"},
        representative_site_id=uuid4(),
        representative_job_id=uuid4(),
        source_key="site:mu0",
        member_job_ids=[uuid4(), uuid4()],
        position_spread_ang=0.05,
        pinned=True,
        stale_reason="Its analysis was deleted.",
        notes="Near the O plane",
    )

    assert project_codec.stopping_site_from_dict(to_jsonable(record)) == record


def test_uep_stopping_site_round_trips_with_blank_charge_state() -> None:
    record = StoppingSite(
        name="UEP site 1",
        name_is_custom=True,
        charge_state="",
        host_structure_id=uuid4(),
        fractional_position=[0.25, 0.25, 0.25],
        wyckoff_label="1b",
        multiplicity=1,
        relative_energy_ev=0.0,
        rank=1,
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        cluster_index=1,
        grouping={"uep_kind": "batch", "method": "symmetry_distance", "threshold_ang": 0.25},
        representative_job_id=uuid4(),
        source_key="uep:job-1:0",
        pinned=False,
        notes="Unrelaxed UEP minimum",
    )

    assert project_codec.stopping_site_from_dict(to_jsonable(record)) == record
    assert (
        project_codec.stopping_site_from_dict(
            {"id": str(uuid4()), "origin_kind": STOPPING_SITE_UEP_ORIGIN, "charge_state": " "}
        ).charge_state
        == ""
    )


def test_a_malformed_stopping_site_loads_with_safe_defaults() -> None:
    record = project_codec.stopping_site_from_dict(
        {
            "id": str(uuid4()),
            "charge_state": " ",
            "fractional_position": "bad",
            "rank": "x",
            "member_job_ids": ["not-a-uuid", None],
            "pinned": "yes",
            "notes": 5,
        }
    )

    assert record.charge_state == "positive_muon"
    assert record.fractional_position == [0.0, 0.0, 0.0]
    assert record.rank == 0
    assert record.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
    assert record.member_job_ids == []
    assert record.pinned is False
    assert record.notes == ""


def test_project_from_dict_drops_malformed_recommended_defaults() -> None:
    payload = {
        "id": str(uuid4()),
        "name": "Defaults",
        "schema_version": 1,
        "created_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "modified_at": datetime(2026, 1, 2, tzinfo=UTC).isoformat(),
        "recommended_cutoff_energy": "not-a-number",
        "recommended_cutoff_method": "   ",
        "recommended_kpoint_grid": [4, "x", 4],
        "recommended_kpoint_lattice": [[1.0, 0.0, 0.0], [0.0, 1.0], [0.0, 0.0, 1.0]],
        "recommended_xc_functional": " pbe ",
        "recommended_cutoff_xc_functional": "",
    }

    project = project_codec.project_from_dict(payload)

    assert project.recommended_cutoff_energy is None
    assert project.recommended_cutoff_method is None
    assert project.recommended_kpoint_grid is None
    assert project.recommended_kpoint_lattice is None
    assert project.recommended_xc_functional == "PBE"
    assert project.recommended_cutoff_xc_functional is None


@pytest.mark.parametrize(
    ("value", "expected"), [(" pbe ", "PBE"), ("LDA", "LDA"), ("  ", None), (None, None), (3, None)]
)
def test_normalized_xc_functional(value: object, expected: str | None) -> None:
    assert project_codec.normalized_xc_functional(value) == expected


def test_jobs_in_creation_order_backfills_legacy_jobs_from_provenance() -> None:
    first, second = uuid4(), uuid4()
    record = ProvenanceRecord(
        timestamp=datetime(2026, 3, 1, tzinfo=UTC),
        action="submit_jobs",
        output_entity_ids=[second, first],
    )
    payloads = [_job_payload(id=str(first)), _job_payload(id=str(second))]

    jobs = project_codec.jobs_in_creation_order(payloads, [record])

    # The batch record lists ``second`` first, so it was created first.
    assert list(jobs) == [second, first]
    assert jobs[second].created_at < jobs[first].created_at


def test_entity_decoders_cover_every_independently_loaded_document_mapping() -> None:
    mappings = {
        item.name
        for item in fields(ProjectDocument)
        if item.name
        not in {
            "project_root",
            "project",
            "jobs",
            "provenance",
            "ui_state",
            "integrity_warnings",
            "pending_migration_save",
        }
    }

    assert set(project_codec.ENTITY_DECODERS) == mappings


def test_structure_round_trips_through_entity_decoder() -> None:
    structure = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        parent_structure_id=uuid4(),
    )

    assert project_codec.ENTITY_DECODERS["structures"](to_jsonable(structure)) == structure


@pytest.mark.parametrize("stored", ["delta-threshold", "derivative", "asymptotic", "converged"])
def test_project_from_dict_reads_any_convergence_method_as_converged(stored: str) -> None:
    payload = {
        "id": str(uuid4()),
        "name": "Defaults",
        "schema_version": 6,
        "created_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "modified_at": datetime(2026, 1, 2, tzinfo=UTC).isoformat(),
        "recommended_cutoff_method": stored,
        "recommended_kpoint_method": stored,
    }

    project = project_codec.project_from_dict(payload)

    assert project.recommended_cutoff_method == CONVERGED_DEFAULT_METHOD
    assert project.recommended_kpoint_method == CONVERGED_DEFAULT_METHOD


def test_project_from_dict_keeps_a_manual_default() -> None:
    payload = {
        "id": str(uuid4()),
        "name": "Defaults",
        "schema_version": 6,
        "created_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "modified_at": datetime(2026, 1, 2, tzinfo=UTC).isoformat(),
        "recommended_cutoff_method": " manual ",
        "recommended_kpoint_method": "manual",
    }

    project = project_codec.project_from_dict(payload)

    assert project.recommended_cutoff_method == MANUAL_DEFAULT_METHOD
    assert project.recommended_kpoint_method == MANUAL_DEFAULT_METHOD


def test_a_generation_run_round_trips_and_reads_malformed_optional_values_as_none() -> None:
    run = GenerationRun(
        method="random",
        parameters={"count": 4},
        seed=7,
        uses_symmetry=True,
        symmetry_tolerance_ang=1e-3,
        space_group_symbol="P4_2/mnm",
        space_group_number=136,
        symmetry_operation_count=16,
        site_ids=[uuid4()],
        moves=[GenerationRunMove(anchor_fractional=[0.5, 0.5, 0.5], original_positions={})],
    )

    assert project_codec.generation_run_from_dict(to_jsonable(run)) == run

    sparse = project_codec.generation_run_from_dict(
        {"id": str(uuid4()), "seed": "not a seed", "min_muon_muon_ang": "x", "moves": "bad"}
    )
    assert (sparse.seed, sparse.min_muon_muon_ang, sparse.moves, sparse.method) == (
        None,
        None,
        [],
        "",
    )


def test_a_generation_run_with_malformed_moves_and_site_ids_still_loads() -> None:
    good = uuid4()
    run = project_codec.generation_run_from_dict(
        {
            "id": str(uuid4()),
            "site_ids": [str(good), "not-a-uuid", None],
            "created_at": "yesterday",
            "moves": [
                {
                    "anchor_fractional": [None, 0, 0],
                    "original_positions": {"a": [0.1, 0.2, 0.3], "b": "bad"},
                    "moved_at": 3,
                }
            ],
        }
    )

    assert run.site_ids == [good]
    assert run.moves[0].anchor_fractional == [0.0, 0.0, 0.0]
    assert run.moves[0].original_positions == {"a": [0.1, 0.2, 0.3]}


def test_an_analysis_workspace_round_trips_and_tolerates_malformed_optional_fields() -> None:
    host_id = uuid4()
    job_id = uuid4()
    site_id = uuid4()
    notes_only_id = uuid4()
    annotation = {
        "site_id": str(site_id),
        "name": "Interstitial A",
        "name_is_custom": True,
        "notes": "Near O",
        "representative_job_id": str(job_id),
        "member_job_ids": [str(job_id)],
        "fractional_position": [0.25, 0.25, 0.25],
    }
    workspace = RelaxationAnalysisWorkspace(
        name="Positive muon analysis",
        charge_state="positive_muon",
        host_structure_id=host_id,
        job_ids=[job_id],
        clustering={"method": "connected", "result": {"clusters": []}},
        position=2,
        preserved_site_annotations=[annotation],
    )

    assert project_codec.analysis_workspace_from_dict(to_jsonable(workspace)) == workspace
    assert project_codec.ENTITY_DECODERS["analysis_workspaces"](to_jsonable(workspace)) == workspace

    # Existing 8-argument positional construction keeps created_at at position 8.
    created = datetime(2026, 2, 1, tzinfo=UTC)
    positional = RelaxationAnalysisWorkspace(
        workspace.id,
        "Positional",
        "positive_muon",
        host_id,
        [job_id],
        {},
        1,
        created,
    )
    assert positional.created_at == created
    assert positional.preserved_site_annotations == []

    # Older schema-11 workspaces without preserved_site_annotations decode cleanly as [].
    legacy_payload = to_jsonable(workspace)
    legacy_payload.pop("preserved_site_annotations")
    assert (
        project_codec.analysis_workspace_from_dict(legacy_payload).preserved_site_annotations == []
    )

    sparse = project_codec.analysis_workspace_from_dict(
        {
            "id": str(uuid4()),
            "name": "   ",
            "host_structure_id": "bad",
            "job_ids": [str(job_id), "bad", None],
            "clustering": "not a dict",
            "position": "not an int",
            "preserved_site_annotations": "not a list",
            "created_at": "not a date",
        }
    )
    assert sparse.name == "Relaxation analysis"
    assert sparse.charge_state == "positive_muon"
    assert sparse.host_structure_id is None
    assert sparse.job_ids == [job_id]
    assert sparse.clustering == {}
    assert sparse.position == 0
    assert sparse.preserved_site_annotations == []

    # Malformed entries in preserved_site_annotations are skipped; valid ones are normalized.
    mixed = project_codec.analysis_workspace_from_dict(
        {
            "id": str(uuid4()),
            "preserved_site_annotations": [
                "not a dict",
                {
                    "site_id": "bad-uuid",
                    "name": "A",
                    "name_is_custom": True,
                    "fractional_position": [0.0, 0.0, 0.0],
                },
                {
                    "site_id": str(uuid4()),
                    "name": "NaN pos",
                    "name_is_custom": True,
                    "fractional_position": [float("nan"), 0.0, 0.0],
                },
                {
                    "site_id": str(uuid4()),
                    "name": "Overflow pos",
                    "name_is_custom": True,
                    "fractional_position": [10**400, 0.0, 0.0],
                },
                {
                    "site_id": str(uuid4()),
                    "name": "   ",
                    "name_is_custom": True,
                    "notes": "   ",
                    "fractional_position": [0.1, 0.2, 0.3],
                },
                {
                    "site_id": str(notes_only_id),
                    "name": "Ignored default",
                    "name_is_custom": False,
                    "notes": "Keep note",
                    "representative_job_id": str(job_id),
                    "member_job_ids": [],
                    "fractional_position": [0.1, 0.2, 0.3],
                },
                {
                    "site_id": str(notes_only_id),
                    "name": "Duplicate",
                    "name_is_custom": True,
                    "notes": "Should be ignored",
                    "fractional_position": [0.5, 0.5, 0.5],
                },
            ],
        }
    )
    assert mixed.preserved_site_annotations == [
        {
            "site_id": str(notes_only_id),
            "name": "",
            "name_is_custom": False,
            "notes": "Keep note",
            "representative_job_id": str(job_id),
            "member_job_ids": [str(job_id)],
            "fractional_position": [0.1, 0.2, 0.3],
        }
    ]


def test_project_from_dict_decodes_muon_sites_summary_and_ignores_malformed_entries() -> None:
    payload = {
        "id": str(uuid4()),
        "name": "Summary",
        "schema_version": 9,
        "created_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "modified_at": datetime(2026, 1, 2, tzinfo=UTC).isoformat(),
        "muon_sites_summary": {
            "positive_muon": {"workspace_id": str(uuid4()), "sites": []},
            "junk": "not a dict",
        },
    }

    project = project_codec.project_from_dict(payload)
    assert list(project.muon_sites_summary) == ["positive_muon"]
    assert project_codec.project_from_dict(to_jsonable(project)).muon_sites_summary == (
        project.muon_sites_summary
    )

    bad = project_codec.project_from_dict({**payload, "muon_sites_summary": "bad"})
    assert bad.muon_sites_summary == {}


def test_magnetic_structure_sample_and_row_round_trip_and_tolerate_malformed_fields() -> None:
    host_id = uuid4()
    stop_id = uuid4()
    mag_struct = SavedMagneticStructure(
        name="Helical order",
        host_structure_id=host_id,
        model={"schema_version": 2, "components": []},
    )
    sample = SavedSample(
        name="Plate (001)",
        host_structure_id=host_id,
        sample={"shape": "infinite_plate", "plate_normal_axis": "c"},
    )
    row = MagneticFieldRow(
        label="4a · site 1",
        host_structure_id=host_id,
        stopping_site_id=stop_id,
        manual_fractional_position=None,
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
        include_equivalent_sites=False,
        include_distortion=True,
        contact_coupling=0.45,
        contact_coupling_unit="T_per_muB",
        contact_nnn=4,
        contact_rcont=8.5,
        use_measured_magnetization=True,
        measured_magnetization=(0.0, 0.0, 1.5),
        calculated_fingerprint="abc123",
        last_error="",
        position=3,
        legacy_owner="magnetic_fields",
    )

    assert project_codec.magnetic_structure_from_dict(to_jsonable(mag_struct)) == mag_struct
    assert (
        project_codec.ENTITY_DECODERS["magnetic_structures"](to_jsonable(mag_struct)) == mag_struct
    )
    assert project_codec.magnetic_sample_from_dict(to_jsonable(sample)) == sample
    assert project_codec.ENTITY_DECODERS["magnetic_samples"](to_jsonable(sample)) == sample
    assert project_codec.magnetic_field_row_from_dict(to_jsonable(row)) == row
    assert project_codec.ENTITY_DECODERS["magnetic_field_rows"](to_jsonable(row)) == row

    bad_struct = project_codec.magnetic_structure_from_dict(
        {"id": str(uuid4()), "name": 123, "host_structure_id": "bad", "model": "bad"}
    )
    assert bad_struct.name == ""
    assert bad_struct.host_structure_id is None
    assert bad_struct.model == {}

    bad_sample = project_codec.magnetic_sample_from_dict(
        {"id": str(uuid4()), "name": None, "host_structure_id": "bad", "sample": []}
    )
    assert bad_sample.name == ""
    assert bad_sample.host_structure_id is None
    assert bad_sample.sample == {}

    bad_row = project_codec.magnetic_field_row_from_dict(
        {
            "id": str(uuid4()),
            "label": "  ",
            "host_structure_id": "bad",
            "stopping_site_id": "bad",
            "manual_fractional_position": [0.1, "bad", 0.3],
            "include_equivalent_sites": "nope",
            "include_distortion": "yes",
            "contact_coupling": float("nan"),
            "contact_coupling_unit": "  ",
            "contact_nnn": True,
            "contact_rcont": float("inf"),
            "use_measured_magnetization": "yes",
            "measured_magnetization": [True, 0.0, 0.0],
            "calculated_fingerprint": "  ",
            "last_error": 42,
            "position": False,
            "created_at": "invalid",
        }
    )
    assert bad_row.label == ""
    assert bad_row.host_structure_id is None
    assert bad_row.stopping_site_id is None
    assert bad_row.manual_fractional_position is None
    assert bad_row.include_equivalent_sites is True
    assert bad_row.include_distortion is False
    assert bad_row.contact_coupling == 0.0
    assert bad_row.contact_coupling_unit == "angstrom^-3"
    assert bad_row.contact_nnn is None
    assert bad_row.contact_rcont is None
    assert bad_row.use_measured_magnetization is False
    assert bad_row.measured_magnetization is None
    assert bad_row.calculated_fingerprint is None
    assert bad_row.last_error == ""
    assert bad_row.position == 0


def test_magnetic_field_row_decoder_validates_contact_ranges_and_units() -> None:
    out_of_range_low = project_codec.magnetic_field_row_from_dict(
        {
            "id": str(uuid4()),
            "contact_coupling_unit": "not_a_unit",
            "contact_nnn": 0,
            "contact_rcont": 0.05,
        }
    )
    assert out_of_range_low.contact_coupling_unit == "angstrom^-3"
    assert out_of_range_low.contact_nnn is None
    assert out_of_range_low.contact_rcont is None

    out_of_range_high = project_codec.magnetic_field_row_from_dict(
        {
            "id": str(uuid4()),
            "contact_coupling_unit": "kG_per_muB",
            "contact_nnn": 65,
            "contact_rcont": 100.5,
        }
    )
    assert out_of_range_high.contact_coupling_unit == "angstrom^-3"
    assert out_of_range_high.contact_nnn is None
    assert out_of_range_high.contact_rcont is None

    valid_edges = project_codec.magnetic_field_row_from_dict(
        {
            "id": str(uuid4()),
            "contact_coupling_unit": "MHz_per_muB",
            "contact_nnn": 64,
            "contact_rcont": 0.126,
        }
    )
    assert valid_edges.contact_coupling_unit == "MHz_per_muB"
    assert valid_edges.contact_nnn == 64
    assert valid_edges.contact_rcont == 0.13

    # Aliases canonicalize to angstrom^-3, and overflow floats (1e400 -> inf) never abort load.
    aliased_and_overflow = project_codec.magnetic_field_row_from_dict(
        {
            "id": str(uuid4()),
            "contact_coupling_unit": "a^-3",
            "contact_nnn": 1e400,
            "position": float("inf"),
        }
    )
    assert aliased_and_overflow.contact_coupling_unit == "angstrom^-3"
    assert aliased_and_overflow.contact_nnn is None
    assert aliased_and_overflow.position == 0

    ang_alias = project_codec.magnetic_field_row_from_dict(
        {"id": str(uuid4()), "contact_coupling_unit": "ang^-3"}
    )
    assert ang_alias.contact_coupling_unit == "angstrom^-3"
