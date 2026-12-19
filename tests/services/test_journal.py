"""Tests for journal derivation and export from provenance."""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Project, ProvenanceRecord
from mufinder.services import site_generation_service
from mufinder.services.project_document import ProjectDocument
from tests.support.symmetry_hosts import cof2_host
from tests.support.launcher_messages import OPEN_MPI_ABORT_NOTICE
from tests.support.journal import (
    barrier_record,
    generation_record,
    hyperfine_record,
    pristine_record,
)
from mufinder.services.magnetic_field_settings import phase_sampling_label
from mufinder.services.journal import (
    build_journal,
    day_label,
    short_day_label,
    entry_details,
    entry_meta_text,
    export_journal,
    findings_only,
    render_journal_markdown,
    recent_entries,
    render_journal_text,
    stamp_label,
)


def test_build_journal_groups_entries_by_day_and_maps_actions() -> None:
    first = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action="import_structure",
        workflow_stage=WorkflowStage.MUON_GENERATION,
        parameters={"source_file": "/tmp/host.cif"},
        output_entity_ids=[uuid4()],
    )
    second = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 15, 0, tzinfo=UTC),
        action="set_recommended_cutoff",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        parameters={
            "recommended_cutoff_energy": 600.0,
            "recommended_cutoff_method": "energy_window",
        },
    )
    third = ProvenanceRecord(
        timestamp=datetime(2026, 4, 22, 10, 0, tzinfo=UTC),
        action="job_completed",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={
            "job_label": "relax_row_1",
            "execution_target": "local",
            "result_total_energy": -123.45,
            "result_max_force": 0.02,
            "derived_structure_count": 1,
        },
        job_id=uuid4(),
    )

    journal = build_journal("JournalTest", [second, third, first])

    assert [day.date_label for day in journal.days] == [
        "Tuesday 21 April 2026",
        "Wednesday 22 April 2026",
    ]
    assert [entry.title for entry in journal.days[0].entries] == [
        "Host structure imported",
        "Recommended cutoff adopted",
    ]
    assert journal.days[0].entries[1].stamp_kind == "success"
    assert journal.days[1].entries[0].title == "Calculation completed"
    assert journal.days[1].entries[0].workflow_label == "Pristine Relaxation"


def test_recent_entries_are_the_newest_first_up_to_the_limit(tmp_path: Path) -> None:
    document = ProjectDocument(project_root=tmp_path, project=Project(name="Recent"))
    assert recent_entries(document) == ()
    for day in range(1, 8):
        document.provenance.append(
            ProvenanceRecord(
                timestamp=datetime(2026, 4, day, 9, 0, tzinfo=UTC),
                action="set_recommended_cutoff",
                workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
                parameters={"recommended_cutoff_energy": 100.0 * day},
            )
        )

    entries = recent_entries(document)

    assert [entry.timestamp.day for entry in entries] == [7, 6, 5, 4, 3]
    assert [entry.timestamp.day for entry in recent_entries(document, 2)] == [7, 6]
    assert recent_entries(document, 0) == ()
    assert day_label(entries[0].timestamp) == "Tuesday 07 April 2026"
    assert short_day_label(entries[0].timestamp) == "07 Apr 2026"


def test_rendered_journal_omits_clock_times() -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 45, 12, tzinfo=UTC),
        action="submit_jobs",
        workflow_stage=WorkflowStage.UEP,
        parameters={
            "execution_target": "local",
            "job_count": 2,
            "job_labels": ["uep_a", "uep_b"],
        },
    )
    journal = build_journal("NoTimes", [record])

    text = render_journal_text(journal)
    markdown = render_journal_markdown(journal)

    assert "09:45" not in text
    assert "09:45" not in markdown
    assert "Tuesday 21 April 2026" in text
    assert "## Tuesday 21 April 2026" in markdown


def test_job_continuation_entry_names_the_reused_directory() -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 8, 1, 11, 0, tzinfo=UTC),
        action="job_continuation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={
            "job_label": "relax_row_1",
            "calc_type": "castep_pristine_relaxation",
            "execution_target": "scarf",
            "preserved_remote_directory": True,
            "remote_directory": "/scratch/user/relax_row_1",
        },
        job_id=uuid4(),
    )

    journal = build_journal("ContinueTest", [record])
    entry = journal.days[0].entries[0]

    assert entry.title == "Calculation continued"
    assert entry.stamp_kind == "milestone"
    assert "relax_row_1" in entry.body
    assert "/scratch/user/relax_row_1" in entry.body
    assert entry.workflow_label == "Pristine Relaxation"
    assert entry.linked_job_id == record.job_id


def test_job_continuation_entry_omits_directory_for_a_local_job() -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 8, 1, 11, 0, tzinfo=UTC),
        action="job_continuation",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        parameters={
            "job_label": "mu_row_1",
            "execution_target": "local",
            "preserved_remote_directory": False,
            "remote_directory": None,
        },
    )

    journal = build_journal("ContinueLocal", [record])
    entry = journal.days[0].entries[0]

    assert entry.title == "Calculation continued"
    assert "reusing" not in entry.body


def test_export_journal_writes_text_and_markdown(tmp_path: Path) -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 12, 0, tzinfo=UTC),
        action="create_comparison_table",
        parameters={"table_label": "Comparison 1", "dft_structure_count": 2},
        output_entity_ids=[uuid4()],
    )
    journal = build_journal("ExportMe", [record])

    text_path = tmp_path / "journal.txt"
    md_path = tmp_path / "journal.md"
    export_journal(journal, text_path, format_name="text")
    export_journal(journal, md_path, format_name="markdown")

    text = text_path.read_text(encoding="utf-8")
    markdown = md_path.read_text(encoding="utf-8")

    assert "ExportMe Journal" in text
    assert "Comparison table created" in text
    assert "# ExportMe Journal" in markdown
    assert "**[Completed] Comparison table created**" in markdown


def test_journal_describes_project_xc_functional_defaults() -> None:
    records = [
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
            action="set_recommended_cutoff",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            parameters={
                "recommended_cutoff_energy": 600.0,
                "recommended_cutoff_xc_functional": "PBE",
            },
        ),
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 10, 0, tzinfo=UTC),
            action="set_recommended_kpoint_grid",
            workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
            parameters={
                "recommended_kpoint_grid": [4, 4, 4],
                "recommended_kpoint_xc_functional": "PBE",
            },
        ),
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 11, 0, tzinfo=UTC),
            action="set_recommended_xc_functional",
            parameters={"recommended_xc_functional": "PBESOL"},
        ),
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 12, 0, tzinfo=UTC),
            action="set_recommended_xc_functional",
            parameters={"recommended_xc_functional": None},
        ),
    ]

    entries = build_journal("XC", records).days[0].entries

    assert entries[0].body == (
        "Set the project default cutoff to 600 eV (converged with the PBE functional)."
    )
    assert entries[1].body == (
        "Set the project default k-point grid to 4×4×4 (converged with the PBE functional)."
    )
    assert entries[2].title == "Default XC functional set"
    assert "PBESOL" in entries[2].body
    assert entries[3].title == "Default XC functional cleared"


def test_journal_distinguishes_manual_and_cleared_defaults() -> None:
    def record(hour: int, action: str, **parameters: object) -> ProvenanceRecord:
        return ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, hour, 0, tzinfo=UTC),
            action=action,
            parameters=parameters,
        )

    entries = (
        build_journal(
            "Manual",
            [
                record(
                    9,
                    "set_recommended_cutoff",
                    recommended_cutoff_energy=800.0,
                    recommended_cutoff_method="manual",
                ),
                record(
                    10,
                    "set_recommended_kpoint_grid",
                    recommended_kpoint_grid=[6, 6, 4],
                    recommended_kpoint_method="manual",
                ),
                record(11, "clear_recommended_cutoff"),
                record(12, "clear_recommended_kpoint_grid"),
            ],
        )
        .days[0]
        .entries
    )

    assert [entry.title for entry in entries] == [
        "Default cutoff set manually",
        "Default k-point grid set manually",
        "Default cutoff cleared",
        "Default k-point grid cleared",
    ]
    assert "800 eV by hand" in entries[0].body
    assert "6×6×4 by hand" in entries[1].body


@pytest.mark.parametrize("method", ["converged", "delta-threshold", "asymptotic", None])
def test_journal_adopted_defaults_name_no_convergence_method(method: str | None) -> None:
    def record(hour: int, action: str, **parameters: object) -> ProvenanceRecord:
        return ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, hour, 0, tzinfo=UTC),
            action=action,
            parameters=parameters,
        )

    entries = (
        build_journal(
            "Adopted",
            [
                record(
                    9,
                    "set_recommended_cutoff",
                    recommended_cutoff_energy=600.0,
                    recommended_cutoff_method=method,
                    recommended_cutoff_xc_functional="PBE",
                ),
                record(
                    10,
                    "set_recommended_kpoint_grid",
                    recommended_kpoint_grid=[4, 4, 6],
                    recommended_kpoint_method=method,
                ),
            ],
        )
        .days[0]
        .entries
    )

    assert [entry.title for entry in entries] == [
        "Recommended cutoff adopted",
        "Recommended k-point grid adopted",
    ]
    assert entries[0].body.startswith("Set the project default cutoff to 600 eV")
    assert entries[1].body.startswith("Set the project default k-point grid to 4×4×6")
    for entry in entries:
        assert " using " not in entry.body


def test_journal_counts_cutoffs_under_either_configuration_key() -> None:
    # Provenance is never migrated: records from before schema 2 may hold the
    # sweep only under the legacy ``cutoff_energies`` key.
    def configured(configuration: dict[str, object]) -> ProvenanceRecord:
        return ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
            action="configure_convergence_cutoff",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            parameters={"configuration": configuration},
        )

    records = [
        configured({"cutoff_energies": [300.0, 360.0]}),
        configured(
            {"sweep_values": [300.0, 360.0, 420.0], "cutoff_energies": [300.0, 360.0, 420.0]}
        ),
        configured({"sweep_values": [300.0, 360.0, 420.0, 480.0]}),
    ]

    bodies = [entry.body for entry in build_journal("Cutoffs", records).days[0].entries]

    assert bodies == [
        f"Prepared a cutoff convergence sweep with {count} cutoff values." for count in (2, 3, 4)
    ]


def test_symmetry_unavailable_entry_warns_with_the_recorded_reason() -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 10, 29, 9, 0, tzinfo=UTC),
        action="symmetry_unavailable",
        workflow_stage=WorkflowStage.MUON_GENERATION,
        actor="system",
        description="Host symmetry was not detected: species 'Xx' name no element.",
    )

    entry = build_journal("Symmetry", [record]).days[0].entries[0]

    assert entry.title == "Host symmetry not detected"
    assert entry.stamp_kind == "warning"
    assert entry.body == record.description


def _muon_sites_record(action: str, **fields: object) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=datetime(2026, 10, 30, 9, 0, tzinfo=UTC),
        action=action,
        workflow_stage=WorkflowStage.MUON_GENERATION,
        actor="user",
        **fields,  # type: ignore[arg-type]
    )


def test_a_generation_entry_prints_the_run_line_and_seed(tmp_path: Path) -> None:
    document = ProjectDocument(project_root=tmp_path, project=Project(name="Runs"))
    host = cof2_host()
    document.structures[host.id] = host
    document.project.host_structure_id = host.id
    outcome = site_generation_service.generate_candidate_sites(
        document,
        method="random",
        parameters={"selection_mode": "count", "count": 3, "min_muon_atom": 1.0, "seed": 42},
    )

    entry = build_journal("Runs", outcome.provenance).days[0].entries[0]

    assert entry.title == "Muon sites generated"
    assert entry.body.startswith("Random, 3 starts, ≥ ")
    assert entry.body.endswith(", ≥ 1.0 Å from atoms, P4₂/mnm (16 ops), seed 42.")


def test_a_generation_entry_without_a_run_keeps_the_older_sentence() -> None:
    entry = build_journal("Old", [generation_record(9, count=2)]).days[0].entries[0]

    assert entry.body == "Generated 0 muon sites with 'Random generation'."


def test_a_generation_entry_without_a_run_never_shows_an_unknown_method_id() -> None:
    record = generation_record(9)
    record.parameters["method"] = "legacy_grid"

    entry = build_journal("Old", [record]).days[0].entries[0]

    assert entry.body == "Generated 0 muon sites."


def test_journal_describes_cluster_positions_staging_and_removal() -> None:
    ids = [uuid4(), uuid4()]
    labels = {"site_labels": ["Random Site 1", "Random Site 2"]}
    records = [
        _muon_sites_record(
            "cluster_candidate_positions",
            parameters={**labels, "anchor_fractional": [0.25, 0.25, 0.25]},
            input_entity_ids=ids,
            output_entity_ids=ids,
        ),
        _muon_sites_record(
            "stage_muon_relaxation_sites",
            parameters=labels,
            input_entity_ids=ids,
            output_entity_ids=ids,
        ),
        _muon_sites_record(
            "unstage_muon_relaxation_sites",
            parameters=labels,
            input_entity_ids=ids,
            output_entity_ids=ids,
        ),
        _muon_sites_record("delete_candidates", parameters=labels, input_entity_ids=ids),
    ]

    entries = build_journal("Starts", records).days[0].entries

    assert [(entry.title, entry.body) for entry in entries] == [
        (
            "Muon starts clustered",
            "Moved 2 generated muon sites to the symmetry-equivalent positions nearest the "
            "anchor (0.2500, 0.2500, 0.2500): Random Site 1, Random Site 2. The original "
            "positions are kept in the project's provenance.",
        ),
        (
            "Muon sites staged for relaxation",
            "Staged 2 generated muon sites for relaxation: Random Site 1, Random Site 2.",
        ),
        (
            "Muon sites unstaged",
            "Returned 2 staged muon sites to generated: Random Site 1, Random Site 2.",
        ),
        (
            "Generated muon sites removed",
            "Removed 2 generated muon sites: Random Site 1, Random Site 2.",
        ),
    ]


def test_journal_describes_workspace_creation_and_grouping() -> None:
    records = [
        _muon_sites_record(
            "create_analysis_workspace",
            parameters={
                "workspace_name": "Mu+ sites",
                "charge_state_label": "positive muon",
                "relaxation_count": 6,
            },
        ),
        _muon_sites_record(
            "group_relaxed_sites",
            parameters={
                "workspace_name": "Mu+ sites",
                "site_count": 6,
                "distinct_site_count": 2,
                "grouping_summary": "Connected components within 0.25 Å",
            },
        ),
    ]

    entries = build_journal("Analysis", records).days[0].entries

    assert [(entry.title, entry.body) for entry in entries] == [
        ("Analysis workspace created", "Created 'Mu+ sites' with 6 positive muon relaxations."),
        (
            "Relaxed sites grouped",
            "Grouped 6 relaxed sites in 'Mu+ sites' into 2 distinct sites: Connected "
            "components within 0.25 Å.",
        ),
    ]


def test_a_cluster_positions_entry_names_the_run_only_when_the_starts_had_one() -> None:
    record = _muon_sites_record(
        "cluster_candidate_positions",
        parameters={
            "site_labels": ["Random Site 1"],
            "anchor_fractional": [0.5, 0.5, 0.5],
            "generation_run_ids": [str(uuid4())],
        },
        output_entity_ids=[uuid4()],
    )

    body = build_journal("Starts", [record]).days[0].entries[0].body

    assert body.endswith(
        "The original positions are kept in the project's provenance and with the generation run."
    )


def _job_record(action: str, stage: WorkflowStage, hour: int = 9, **parameters) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, hour, 0, tzinfo=UTC),
        action=action,
        workflow_stage=stage,
        parameters=parameters,
        job_id=None if action == "submit_jobs" else uuid4(),
    )


def _batch(charge_state: str, hour: int) -> list[ProvenanceRecord]:
    """A muon-relaxation submission of two sites and one completion, in ``charge_state``."""

    jobs = [
        {"label": label, "row_label": label, "charge_state": charge_state}
        for label in ("Attached-F Site 1", "Random Site 1")
    ]
    return [
        _job_record(
            "submit_jobs",
            WorkflowStage.MUON_RELAXATION,
            hour,
            execution_target="local",
            job_count=2,
            job_labels=[job["label"] for job in jobs],
            charge_state=charge_state,
            jobs=jobs,
        ),
        _job_record(
            "job_completed",
            WorkflowStage.MUON_RELAXATION,
            hour + 1,
            job_label="Random Site 1",
            row_label="Random Site 1",
            charge_state=charge_state,
            execution_target="local",
        ),
    ]


def test_positive_muon_and_muonium_batches_read_differently() -> None:
    entries = build_journal("Mu", [*_batch("positive_muon", 9), *_batch("muonium", 12)])
    texts = [(entry.title, entry.body) for entry in entries.days[0].entries]

    assert texts == [
        (
            "Muon relaxations launched: positive muon",
            "Submitted 2 jobs to run on this computer: Attached-F Site 1, Random Site 1.",
        ),
        (
            "Positive muon relaxation completed",
            "Positive muon relaxation Random Site 1 finished on this computer.",
        ),
        (
            "Muon relaxations launched: muonium",
            "Submitted 2 jobs to run on this computer: Attached-F Site 1, Random Site 1.",
        ),
        (
            "Muonium relaxation completed",
            "Muonium relaxation Random Site 1 finished on this computer.",
        ),
    ]


def test_a_batch_of_both_charge_states_names_both() -> None:
    record = _job_record(
        "submit_jobs",
        WorkflowStage.MUON_RELAXATION,
        execution_target="SCARF",
        job_count=2,
        job_labels=["Site 1", "Site 1"],
        jobs=[
            {"label": "Site 1", "row_label": "Site 1", "charge_state": "positive_muon"},
            {"label": "Site 1", "row_label": "Site 1", "charge_state": "muonium"},
        ],
    )

    entry = build_journal("Mu", [record]).days[0].entries[0]

    assert entry.title == "Muon relaxations launched: positive muon and muonium"
    assert (
        entry.body == "Submitted 2 jobs to run on SCARF: Site 1 (positive muon), Site 1 (muonium)."
    )


def test_a_batch_from_several_workflows_keeps_the_general_title() -> None:
    record = _job_record(
        "submit_jobs",
        None,
        execution_target="local",
        job_count=2,
        job_labels=["pristine_relax_relax_1", "Site 1"],
        jobs=[
            {"label": "pristine_relax_relax_1", "row_label": "relax_1"},
            {"label": "Site 1", "row_label": "Site 1", "charge_state": "positive_muon"},
        ],
    )

    entry = build_journal("Mixed", [record]).days[0].entries[0]

    assert entry.title == "Calculations launched"
    assert entry.body == "Submitted 2 jobs to run on this computer: relax_1, Site 1."


def test_an_unknown_charge_state_is_not_named_and_a_nameless_job_starts_a_sentence() -> None:
    record = _job_record(
        "job_completed",
        WorkflowStage.MUON_RELAXATION,
        charge_state="negative",
        execution_target="local",
    )

    entry = build_journal("Odd", [record]).days[0].entries[0]

    assert entry.title == "Calculation completed"
    assert entry.body == "A calculation finished on this computer."


@pytest.mark.parametrize(
    ("action", "title", "body"),
    [
        ("job_failed", "Muonium relaxation failed", "failed on SCARF"),
        ("job_stopped", "Muonium relaxation stopped", "stopped on SCARF"),
        ("job_cancelled", "Muonium relaxation cancelled", "was cancelled on SCARF"),
    ],
)
def test_every_outcome_of_a_muon_relaxation_names_its_charge_state(
    action: str, title: str, body: str
) -> None:
    record = _job_record(
        action,
        WorkflowStage.MUON_RELAXATION,
        job_label="Random Site 2",
        row_label="Random Site 2",
        charge_state="muonium",
        execution_target="SCARF",
    )

    entry = build_journal("Mu", [record]).days[0].entries[0]

    assert entry.title == title
    assert entry.body == f"Muonium relaxation Random Site 2 {body}."


def test_a_job_is_described_by_its_workflow_and_row_label() -> None:
    records = [
        _job_record(
            "job_completed",
            WorkflowStage.PRISTINE_RELAXATION,
            job_label="pristine_relax_relax_1",
            row_label="relax_1",
            execution_target="local",
        ),
        _job_record(
            "job_reset",
            WorkflowStage.UEP,
            10,
            job_label="uep_source_01",
            row_label="source_01",
            cleaned_output_directory=False,
        ),
        _job_record(
            "job_continuation",
            WorkflowStage.QUANTUM_CORRECTIONS,
            11,
            job_label="quantum_phonon_Attached-F_Site_1",
            row_label="Attached-F Site 1",
        ),
    ]

    bodies = [entry.body for entry in build_journal("Rows", records).days[0].entries]

    assert bodies == [
        "Pristine relaxation relax_1 finished on this computer.",
        "Reset UEP calculation source_01 back to the ready-to-submit state.",
        "Queued phonon calculation for Attached-F Site 1 for a continuation run.",
    ]


def test_single_job_hyperfine_records_use_hyperfine_calculation_noun() -> None:
    records = [
        _job_record(
            "job_completed",
            WorkflowStage.HYPERFINE_COUPLING,
            0,
            job_label="hyperfine_Site_1",
            row_label="24d · cluster 1",
            execution_target="local",
        ),
        _job_record(
            "job_reset",
            WorkflowStage.HYPERFINE_COUPLING,
            5,
            job_label="hyperfine_Site_1",
            row_label="24d · cluster 1",
            cleaned_output_directory=False,
        ),
        _job_record(
            "job_dismissed",
            WorkflowStage.HYPERFINE_COUPLING,
            10,
            job_label="hyperfine_Site_1_muonium",
            row_label="Manual Site 1 (muonium)",
        ),
    ]

    journal = build_journal("Hyperfine", records)
    bodies = [entry.body for day in journal.days for entry in day.entries]

    assert bodies == [
        "Hyperfine calculation for 24d · cluster 1 finished on this computer.",
        "Reset hyperfine calculation for 24d · cluster 1 back to the ready-to-submit state.",
        "Dismissed hyperfine calculation for Manual Site 1 (muonium) from the Job Dashboard.",
    ]


def test_old_job_records_without_a_charge_state_or_row_label_read_as_before() -> None:
    records = [
        _job_record(
            "submit_jobs",
            WorkflowStage.MUON_RELAXATION,
            execution_target="local",
            job_count=2,
            job_labels=["Attached-F Site 1", "Random Site 1"],
        ),
        _job_record(
            "job_completed",
            WorkflowStage.PRISTINE_RELAXATION,
            10,
            job_label="pristine_relax_relax_1",
            calc_type="castep_pristine_relaxation",
            execution_target="local",
        ),
    ]

    entries = build_journal("Old", records).days[0].entries

    assert [(entry.title, entry.body) for entry in entries] == [
        (
            "Muon relaxations launched",
            "Submitted 2 jobs to run on this computer: Attached-F Site 1, Random Site 1.",
        ),
        ("Calculation completed", "pristine_relax_relax_1 finished on this computer."),
    ]


def test_a_single_job_quotes_its_energy_to_a_tenth_of_a_mev_and_its_force_to_three_figures() -> (
    None
):
    record = _job_record(
        "job_completed",
        WorkflowStage.PRISTINE_RELAXATION,
        job_label="relax_1",
        execution_target="local",
        result_total_energy=-5621.874312345,
        result_max_force=0.012300682907871417,
        warnings_count=2,
    )

    body = build_journal("Precision", [record]).days[0].entries[0].body

    assert body == (
        "relax_1 finished on this computer. Total energy -5621.8743 eV. Max force 0.0123 eV/Å. "
        "Recorded 2 warnings."
    )


def test_an_adopted_default_names_the_criterion_it_converged_under() -> None:
    records = [
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
            action="set_recommended_cutoff",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            parameters={
                "recommended_cutoff_energy": 600.0,
                "recommended_cutoff_method": "converged",
                "recommended_cutoff_energy_threshold": 0.001,
                "recommended_cutoff_force_threshold": 0.05,
                "recommended_cutoff_xc_functional": "PBE",
            },
        ),
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 10, 0, tzinfo=UTC),
            action="set_recommended_kpoint_grid",
            workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
            parameters={
                "recommended_kpoint_grid": [4, 4, 6],
                "recommended_kpoint_method": "delta-threshold",
                "recommended_kpoint_energy_threshold": 0.001,
                "recommended_kpoint_force_threshold": 0.05,
                "recommended_kpoint_stress_threshold": 0.1,
            },
        ),
    ]

    bodies = [entry.body for entry in build_journal("Defaults", records).days[0].entries]

    assert bodies == [
        "Set the project default cutoff to 600 eV (converged with the PBE functional): energy "
        "within 0.001 eV/atom and max force within 0.05 eV/Å of the finest cutoff.",
        "Set the project default k-point grid to 4×4×6: energy within 0.001 eV/atom, max force "
        "within 0.05 eV/Å and max stress within 0.1 GPa of the densest grid.",
    ]
    assert not any("delta" in body for body in bodies)


def _configure_record(
    action: str,
    stage: WorkflowStage,
    configuration: dict,
    timestamp: datetime = datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=timestamp,
        action=action,
        workflow_stage=stage,
        parameters={"configuration": configuration},
    )


def test_journal_shows_muon_relaxation_quantum_and_barrier_configuration() -> None:
    rows = [{"label": f"Site {n}", "charge_state": "positive_muon"} for n in range(3)]
    rows.append({"label": "Site 0", "charge_state": "muonium"})
    records = [
        _configure_record(
            "configure_muon_relaxation", WorkflowStage.MUON_RELAXATION, {"rows": rows}
        ),
        _configure_record(
            "configure_quantum_corrections",
            WorkflowStage.QUANTUM_CORRECTIONS,
            {"sources": [{"key": "a"}]},
        ),
        _configure_record(
            "configure_energy_barriers",
            WorkflowStage.ENERGY_BARRIERS,
            {"method": "NEB", "sources": [{"key": "a"}, {"key": "b"}]},
        ),
    ]

    entries = build_journal("Configured", records).days[0].entries

    assert [(entry.title, entry.body, entry.workflow_label) for entry in entries] == [
        (
            "Muon relaxations configured",
            "Prepared 4 muon relaxations (3 positive muon, 1 muonium).",
            "Muon Sites > Relaxations",
        ),
        (
            "Quantum Corrections configured",
            "Prepared phonon calculations for 1 relaxed muon site.",
            "Quantum Corrections",
        ),
        (
            "Energy Barriers configured",
            "Prepared NEB calculations for 2 paths.",
            "Energy Barriers",
        ),
    ]


def test_pristine_and_uep_configurations_say_what_they_prepared() -> None:
    records = [
        _configure_record(
            "configure_pristine_relaxation",
            WorkflowStage.PRISTINE_RELAXATION,
            {"rows": [{"label": "relax_1"}]},
        ),
        _configure_record("configure_uep", WorkflowStage.UEP, {"rows": [{"label": "source_01"}]}),
        _configure_record(
            "configure_uep",
            WorkflowStage.UEP,
            {"rows": [{"label": "source_01"}, {"label": "source_02"}]},
        ),
    ]

    entries = build_journal("Configured", records).days[0].entries

    assert [(entry.title, entry.body) for entry in entries] == [
        ("Pristine relaxation configured", "Prepared 1 pristine relaxation."),
        ("UEP configured", "Prepared 1 UEP calculation."),
        ("UEP configured", "Prepared 2 UEP calculations."),
    ]


def test_a_configuration_names_its_sources_as_their_page_showed_them() -> None:
    sources = [
        {"key": "site-a", "label": "Random Site 1"},
        {"key": "site-a:muonium", "label": "Random Site 1_muonium"},
    ]
    shown = _configure_record(
        "configure_quantum_corrections", WorkflowStage.QUANTUM_CORRECTIONS, {"sources": sources}
    )
    shown.parameters["shown_source_names"] = {
        "site-a": "4c · site 1",
        "site-a:muonium": "4c · site 1 (muonium)",
    }
    path = _configure_record(
        "configure_energy_barriers",
        WorkflowStage.ENERGY_BARRIERS,
        {"sources": [{"key": "p1", "label": "Manual Site 1_to_Manual Site 2_path1"}]},
    )
    path.parameters["shown_source_names"] = {"p1": "8g · site 1 → 16m · site 2"}
    # Written before the shown names were recorded: the stored labels, as before.
    older = _configure_record(
        "configure_quantum_corrections", WorkflowStage.QUANTUM_CORRECTIONS, {"sources": sources}
    )

    entries = build_journal("Named", [shown, path, older]).days[0].entries

    assert [entry.detail_lines for entry in entries] == [
        ("2 sources: 4c · site 1, 4c · site 1 (muonium)",),
        ("1 source: 8g · site 1 → 16m · site 2",),
        ("2 sources: Random Site 1, Random Site 1_muonium",),
    ]


def test_the_project_defaults_and_comparison_tables_name_their_page() -> None:
    functional = _only_entry(
        _details_record("set_recommended_xc_functional", recommended_xc_functional="PBE")
    )
    cleared = _only_entry(_details_record("set_recommended_xc_functional"))
    table_id = uuid4()
    table = _only_entry(
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 9, 30, tzinfo=UTC),
            action="create_comparison_table",
            parameters={"table_label": "Comparison 1", "dft_structure_count": 1},
            output_entity_ids=[table_id],
        )
    )

    for entry in (functional, cleared):
        assert (entry.workflow_label, entry.route, entry.open_label) == (
            "Convergence Testing",
            "convergence",
            "Open in Convergence Testing",
        )
    assert functional.title == "Default XC functional set"
    assert table.workflow_label == "Pristine Relaxation"
    assert table.open_label == "Open in 'Comparison 1'"


@pytest.mark.parametrize(
    ("stage", "one", "several"),
    [
        (WorkflowStage.CONVERGENCE_CUTOFF, "Cutoff convergence launched", None),
        (WorkflowStage.CONVERGENCE_KPOINT, "K-point convergence launched", None),
        (
            WorkflowStage.PRISTINE_RELAXATION,
            "Pristine relaxation launched",
            "Pristine relaxations launched",
        ),
        (WorkflowStage.UEP, "UEP calculation launched", "UEP calculations launched"),
        (
            WorkflowStage.HYPERFINE_COUPLING,
            "Hyperfine calculation launched",
            "Hyperfine calculations launched",
        ),
        (
            WorkflowStage.QUANTUM_CORRECTIONS,
            "Phonon calculation launched",
            "Phonon calculations launched",
        ),
        (WorkflowStage.ENERGY_BARRIERS, "NEB calculation launched", "NEB calculations launched"),
        (None, "Calculations launched", "Calculations launched"),
    ],
)
def test_a_batch_is_titled_by_its_workflow(
    stage: WorkflowStage | None, one: str, several: str | None
) -> None:
    calc_type = {
        WorkflowStage.QUANTUM_CORRECTIONS: "castep_quantum_phonon",
        WorkflowStage.ENERGY_BARRIERS: "castep_nudged_elastic_band",
    }.get(stage, "castep_job")

    def title(count: int) -> str:
        jobs = [
            {"job_id": str(uuid4()), "label": f"job_{n}", "calc_type": calc_type}
            for n in range(count)
        ]
        record = ProvenanceRecord(
            timestamp=_at(9),
            action="submit_jobs",
            workflow_stage=stage,
            parameters={
                "execution_target": "local",
                "job_labels": [job["label"] for job in jobs],
                "jobs": jobs,
            },
        )
        return build_journal("Titles", [record]).days[0].entries[0].title

    assert title(1) == one
    assert title(6) == (several or one)


@pytest.mark.parametrize(
    ("stage", "calc_type"),
    [
        (WorkflowStage.ENERGY_BARRIERS, "castep_transition_state_search"),
        (WorkflowStage.QUANTUM_CORRECTIONS, "castep_quantum_singlepoint"),
        (WorkflowStage.ENERGY_BARRIERS, None),
        (WorkflowStage.QUANTUM_CORRECTIONS, None),
    ],
)
def test_a_batch_whose_jobs_are_not_known_to_be_phonon_or_neb_keeps_the_general_title(
    stage: WorkflowStage, calc_type: str | None
) -> None:
    job: dict[str, object] = {"job_id": str(uuid4()), "label": "older_job"}
    if calc_type is not None:
        job["calc_type"] = calc_type
    record = ProvenanceRecord(
        timestamp=_at(9),
        action="submit_jobs",
        workflow_stage=stage,
        parameters={"execution_target": "local", "job_labels": ["older_job"], "jobs": [job]},
    )

    assert build_journal("Legacy", [record]).days[0].entries[0].title == "Calculations launched"


def test_a_uep_search_is_named_by_its_row_and_an_older_one_by_its_job() -> None:
    named = _finding_entry(
        "uep_minima_found",
        WorkflowStage.UEP,
        job_label="uep_source_01",
        row_label="source_01",
        minima=[],
    )
    older = _finding_entry(
        "uep_minima_found", WorkflowStage.UEP, job_label="uep_source_01", minima=[]
    )

    assert named.detail_lines[0] == "Batch search of source_01"
    assert older.detail_lines[0] == "Batch search of uep_source_01"


def test_journal_names_the_new_active_host_and_reads_older_records_from_their_description() -> None:
    new = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action="set_active_host_structure",
        parameters={
            "new_host_structure_label": "CoF2 relaxed",
            "previous_host_structure_label": "CoF2",
        },
    )
    old = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 10, 0, tzinfo=UTC),
        action="set_active_host_structure",
        description="Changed active host from 'CoF2 relaxed' to 'CoF2'",
        parameters={"new_host_structure_id": str(uuid4())},
    )

    entries = build_journal("Host", [new, old]).days[0].entries

    assert [(entry.title, entry.body) for entry in entries] == [
        (
            "Active host changed",
            "Made 'CoF2 relaxed' the active host structure in place of 'CoF2'.",
        ),
        ("Active host changed", "Changed active host from 'CoF2 relaxed' to 'CoF2'."),
    ]


def test_journal_shows_a_calculation_dismissed_from_the_dashboard() -> None:
    record = _job_record(
        "job_dismissed",
        WorkflowStage.MUON_RELAXATION,
        job_label="Random Site 3",
        row_label="Random Site 3",
        charge_state="positive_muon",
        execution_target="local",
    )

    entry = build_journal("Dismissed", [record]).days[0].entries[0]

    assert (entry.title, entry.body, entry.stamp_kind) == (
        "Calculation dismissed",
        "Dismissed positive muon relaxation Random Site 3 from the Job Dashboard.",
        "milestone",
    )


def test_stamp_label_names_each_stamp_kind() -> None:
    assert [stamp_label(kind) for kind in ("milestone", "success", "warning", "danger", "x")] == [
        "Milestone",
        "Completed",
        "Attention",
        "Failed",
        "Entry",
    ]


def _at(hour: int, day: int = 21) -> datetime:
    return datetime(2026, 4, day, hour, 0, tzinfo=UTC)


def _submission(job_ids: list, *, hour: int = 9, day: int = 21) -> ProvenanceRecord:
    """A positive-muon relaxation batch of ``Site n``, as the service records it."""

    return ProvenanceRecord(
        timestamp=_at(hour, day),
        action="submit_jobs",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        parameters={
            "execution_target": "local",
            "job_count": len(job_ids),
            "job_labels": [f"Site {n}" for n in range(1, len(job_ids) + 1)],
            "charge_state": "positive_muon",
            "jobs": [
                {
                    "job_id": str(job_id),
                    "label": f"Site {n}",
                    "row_label": f"Site {n}",
                    "charge_state": "positive_muon",
                }
                for n, job_id in enumerate(job_ids, start=1)
            ],
        },
        output_entity_ids=list(job_ids),
    )


def _outcome(
    action: str, job_id, *, label: str = "Site 1", hour: int = 10, day: int = 21, **parameters
) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=_at(hour, day),
        action=action,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        parameters={
            "job_label": label,
            "row_label": label,
            "charge_state": "positive_muon",
            "execution_target": "local",
            **parameters,
        },
        job_id=job_id,
    )


def _titles(journal) -> list[str]:
    return [entry.title for day in journal.days for entry in day.entries]


def test_a_batch_of_ten_completions_is_one_entry_with_a_row_per_job() -> None:
    job_ids = [uuid4() for _ in range(10)]
    records = [_submission(job_ids)] + [
        _outcome(
            "job_completed",
            job_id,
            label=f"Site {n}",
            result_total_energy=-100.0 - n,
            result_max_force=0.01,
            warnings_count=0,
        )
        for n, job_id in enumerate(job_ids, start=1)
    ]

    journal = build_journal("Batch", records)
    entries = journal.days[0].entries

    assert len(journal.days) == 1
    assert len(entries) == 1
    assert entries[0].title == "Muon relaxations launched: positive muon"
    assert entries[0].stamp_kind == "milestone"
    assert entries[0].body == (
        "Submitted 10 jobs to run on this computer: Site 1, Site 2, Site 3, and 7 more. "
        "10 of 10 completed."
    )
    assert [row.label for row in entries[0].job_rows] == [f"Site {n}" for n in range(1, 11)]
    assert {row.status for row in entries[0].job_rows} == {"completed"}
    assert entries[0].job_rows[1].total_energy == -102.0
    assert entries[0].job_rows[1].max_force == 0.01
    assert entries[0].job_rows[1].warnings_count == 0
    assert entries[0].job_rows[1].failure_reason is None


def test_a_mixed_batch_keeps_a_card_for_each_failure_with_its_reason() -> None:
    job_ids = [uuid4() for _ in range(3)]
    records = [
        _submission(job_ids),
        _outcome("job_completed", job_ids[0], label="Site 1"),
        _outcome(
            "job_failed",
            job_ids[1],
            label="Site 2",
            hour=11,
            failure_reason="walltime",
            error_message="Slurm reported TIMEOUT",
        ),
        _outcome("job_completed", job_ids[2], label="Site 3", hour=12),
    ]

    entries = build_journal("Mixed", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Muon relaxations launched: positive muon",
        "Positive muon relaxation failed",
    ]
    assert entries[0].body.endswith("Site 1, Site 2, Site 3. 2 completed, 1 failed.")
    assert entries[1].stamp_kind == "danger"
    assert entries[1].linked_job_id == job_ids[1]
    assert entries[1].body == (
        "Positive muon relaxation Site 2 failed on this computer. "
        "The scheduler stopped the job when it reached its walltime limit. "
        "Slurm reported TIMEOUT."
    )
    failed_row = entries[0].job_rows[1]
    assert failed_row.status == "failed"
    assert failed_row.failure_reason == (
        "The scheduler stopped the job when it reached its walltime limit. Slurm reported TIMEOUT."
    )


@pytest.mark.parametrize(
    ("action", "title", "stamp"),
    [
        ("job_stopped", "Positive muon relaxation stopped", "warning"),
        ("job_cancelled", "Positive muon relaxation cancelled", "warning"),
    ],
)
def test_stopped_and_cancelled_jobs_keep_their_own_cards(
    action: str, title: str, stamp: str
) -> None:
    job_id = uuid4()

    entries = (
        build_journal("Own", [_submission([job_id]), _outcome(action, job_id)]).days[0].entries
    )

    assert [entry.title for entry in entries] == [
        "Muon relaxation launched: positive muon",
        title,
    ]
    assert entries[1].stamp_kind == stamp
    assert entries[0].body.endswith(f"1 of 1 {title.rsplit(' ', 1)[1]}.")


def test_a_batch_still_running_says_how_far_it_has_got() -> None:
    job_ids = [uuid4() for _ in range(4)]
    submitted = _submission(job_ids)

    def body(*outcomes: ProvenanceRecord) -> str:
        return build_journal("Running", [submitted, *outcomes]).days[0].entries[0].body

    assert body().endswith("Site 3, and 1 more.")
    assert body(_outcome("job_completed", job_ids[0])).endswith(" 1 of 4 completed.")
    assert body(
        _outcome("job_completed", job_ids[0]),
        _outcome("job_failed", job_ids[1], label="Site 2"),
    ).endswith(" 2 of 4 finished: 1 completed, 1 failed.")

    rows = build_journal("Running", [submitted]).days[0].entries[0].job_rows
    assert {row.status for row in rows} == {"submitted"}


def test_a_batch_finishing_on_a_later_day_adds_a_finished_line_under_that_day() -> None:
    job_ids = [uuid4(), uuid4()]
    records = [
        _submission(job_ids),
        _outcome("job_completed", job_ids[0], hour=22),
        ProvenanceRecord(
            timestamp=_at(8, 22),
            action="set_recommended_xc_functional",
            parameters={"recommended_xc_functional": "PBE"},
        ),
        _outcome("job_completed", job_ids[1], label="Site 2", hour=9, day=22),
    ]

    journal = build_journal("Later", records)

    assert [day.date_label for day in journal.days] == [
        "Tuesday 21 April 2026",
        "Wednesday 22 April 2026",
    ]
    assert _titles(journal) == [
        "Muon relaxations launched: positive muon",
        "Default XC functional set",
        "Finished: 2 of 2 completed",
    ]
    launch = journal.days[0].entries[0]
    assert launch.body.endswith("2 of 2 completed.")
    line = journal.days[1].entries[-1]
    assert line.stamp_kind == "success"
    assert line.workflow_label == "Muon Sites > Relaxations"
    assert line.body == "Muon relaxations launched: positive muon on Tuesday 21 April 2026."
    assert line.job_rows == ()


def test_a_finished_line_with_failures_asks_for_attention_after_their_card() -> None:
    job_ids = [uuid4(), uuid4()]
    records = [
        _submission(job_ids),
        _outcome("job_completed", job_ids[0], hour=12),
        _outcome("job_failed", job_ids[1], label="Site 2", hour=9, day=22),
    ]

    entries = build_journal("Later", records).days[1].entries

    assert [(entry.title, entry.stamp_kind) for entry in entries] == [
        ("Positive muon relaxation failed", "danger"),
        ("Finished: 1 completed, 1 failed", "warning"),
    ]


def test_no_finished_line_while_a_job_is_outstanding_or_on_the_launch_day() -> None:
    job_ids = [uuid4(), uuid4()]

    unfinished = build_journal(
        "Open", [_submission(job_ids), _outcome("job_completed", job_ids[0], day=22)]
    )
    same_day = build_journal(
        "Same",
        [
            _submission(job_ids),
            _outcome("job_completed", job_ids[0]),
            _outcome("job_completed", job_ids[1], label="Site 2", hour=11),
        ],
    )

    assert _titles(unfinished) == ["Muon relaxations launched: positive muon"]
    assert _titles(same_day) == ["Muon relaxations launched: positive muon"]


def test_an_orphan_completion_renders_on_its_own() -> None:
    orphan = _outcome("job_completed", uuid4(), result_total_energy=-1.5)

    entry = build_journal("Orphan", [_submission([uuid4()]), orphan]).days[0].entries[1]

    assert entry.title == "Positive muon relaxation completed"
    assert entry.stamp_kind == "success"
    assert "Total energy -1.5000 eV." in entry.body


def test_an_old_submission_without_job_ids_folds_nothing() -> None:
    job_id = uuid4()
    old_submission = ProvenanceRecord(
        timestamp=_at(9),
        action="submit_jobs",
        workflow_stage=WorkflowStage.UEP,
        parameters={"execution_target": "local", "job_count": 1, "job_labels": ["uep_a"]},
        output_entity_ids=[job_id],
    )
    old_completion = ProvenanceRecord(
        timestamp=_at(10),
        action="job_completed",
        workflow_stage=WorkflowStage.UEP,
        parameters={"job_label": "uep_a", "execution_target": "local"},
        job_id=job_id,
    )

    entries = build_journal("Old", [old_submission, old_completion]).days[0].entries

    assert [(entry.title, entry.body) for entry in entries] == [
        ("UEP calculation launched", "Submitted 1 job to run on this computer: uep_a."),
        ("Calculation completed", "uep_a finished on this computer."),
    ]
    assert entries[0].job_rows == ()


def test_a_recorded_failure_reason_the_journal_does_not_know_is_left_out() -> None:
    record = _outcome("job_failed", uuid4(), failure_reason="gremlins")

    body = build_journal("Odd", [record]).days[0].entries[0].body

    assert body == "Positive muon relaxation Site 1 failed on this computer."


def test_a_resubmitted_job_counts_towards_its_latest_batch() -> None:
    job_ids = [uuid4(), uuid4()]
    records = [
        _submission(job_ids),
        _outcome("job_completed", job_ids[0]),
        _outcome("job_failed", job_ids[1], label="Site 2", hour=11),
        _outcome("job_reset", job_ids[1], label="Site 2", hour=12),
        _submission([job_ids[1]], hour=13),
        _outcome("job_completed", job_ids[1], label="Site 2", hour=14),
    ]

    entries = build_journal("Retry", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Muon relaxations launched: positive muon",
        "Positive muon relaxation failed",
        "Calculation reset",
        "Muon relaxation launched: positive muon",
    ]
    assert entries[0].body.endswith("1 completed, 1 failed.")
    assert entries[3].body.endswith("1 of 1 completed.")


def test_an_outcome_after_a_continuation_with_no_new_submission_stands_alone() -> None:
    job_id = uuid4()
    records = [
        _submission([job_id]),
        _outcome("job_stopped", job_id),
        _outcome("job_continuation", job_id, hour=11),
        _outcome("job_completed", job_id, hour=12),
    ]

    entries = build_journal("Continued", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Muon relaxation launched: positive muon",
        "Positive muon relaxation stopped",
        "Calculation continued",
        "Positive muon relaxation completed",
    ]
    assert entries[0].body.endswith("1 of 1 stopped.")


def test_a_stopped_job_that_reappears_and_completes_reads_as_completed() -> None:
    job_id = uuid4()
    records = [
        _submission([job_id]),
        _outcome("job_stopped", job_id),
        _outcome("job_completed", job_id, hour=11),
    ]

    entries = build_journal("Reappeared", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Muon relaxation launched: positive muon",
        "Positive muon relaxation stopped",
    ]
    assert entries[0].body.endswith("1 of 1 completed.")
    assert entries[0].job_rows[0].status == "completed"


def test_a_late_failure_keeps_its_card_but_does_not_reopen_a_completed_job() -> None:
    job_id = uuid4()
    records = [
        _submission([job_id]),
        _outcome("job_completed", job_id),
        _outcome("job_failed", job_id, hour=11, error_message="late failure"),
    ]

    entries = build_journal("Late", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Muon relaxation launched: positive muon",
        "Positive muon relaxation failed",
    ]
    assert entries[0].body.endswith("1 of 1 completed.")
    assert entries[0].job_rows[0].status == "completed"


_WALLTIME_SUMMARY = "The scheduler stopped the job when it reached its walltime limit."


@pytest.mark.parametrize(
    ("action", "failure_reason", "error_message", "why"),
    [
        # A walltime stop does not say its reason twice.
        ("job_stopped", "walltime", _WALLTIME_SUMMARY, _WALLTIME_SUMMARY),
        # A launcher notice is never quoted: only the line that says what happened.
        ("job_failed", "unknown", OPEN_MPI_ABORT_NOTICE, "CASTEP stopped without saying why."),
        ("job_failed", "castep_error", OPEN_MPI_ABORT_NOTICE, "CASTEP stopped with an error."),
        (
            "job_failed",
            "unknown",
            f"SCF did not converge\n{OPEN_MPI_ABORT_NOTICE}",
            "SCF did not converge.",
        ),
    ],
    ids=["walltime", "abort-notice", "castep-error-abort-notice", "line-after-abort-notice"],
)
def test_a_failure_entry_says_why_in_one_line(action, failure_reason, error_message, why) -> None:
    record = _outcome(action, uuid4(), failure_reason=failure_reason, error_message=error_message)

    body = build_journal("Why", [record]).days[0].entries[0].body

    verb = "stopped" if action == "job_stopped" else "failed"
    assert body == f"Positive muon relaxation Site 1 {verb} on this computer. {why}"


def test_a_submission_with_a_job_lacking_an_id_forms_no_batch() -> None:
    job_id = uuid4()
    submission = _submission([job_id, uuid4()])
    del submission.parameters["jobs"][1]["job_id"]
    records = [submission, _outcome("job_completed", job_id)]

    entries = build_journal("Partial", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Muon relaxations launched: positive muon",
        "Positive muon relaxation completed",
    ]
    assert entries[0].job_rows == ()


def test_a_batch_of_both_charge_states_labels_its_rows_with_them() -> None:
    job_ids = [uuid4(), uuid4()]
    record = _job_record(
        "submit_jobs",
        WorkflowStage.MUON_RELAXATION,
        execution_target="local",
        job_count=2,
        job_labels=["Site 1", "Site 1"],
        jobs=[
            {"job_id": str(job_ids[0]), "row_label": "Site 1", "charge_state": "positive_muon"},
            {"job_id": str(job_ids[1]), "row_label": "Site 1", "charge_state": "muonium"},
        ],
    )

    entry = build_journal("Mu", [record]).days[0].entries[0]

    assert [row.label for row in entry.job_rows] == ["Site 1 (positive muon)", "Site 1 (muonium)"]


def test_exports_match_the_grouped_entries(tmp_path: Path) -> None:
    job_ids = [uuid4(), uuid4()]
    journal = build_journal(
        "Exported",
        [
            _submission(job_ids),
            _outcome("job_completed", job_ids[0], result_total_energy=-12.3456),
            _outcome(
                "job_failed", job_ids[1], label="Site 2", error_message="SCF did not converge"
            ),
        ],
    )
    text_path = tmp_path / "journal.txt"
    markdown_path = tmp_path / "journal.md"

    export_journal(journal, text_path, format_name="text")
    export_journal(journal, markdown_path, format_name="markdown")

    text = text_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert text == render_journal_text(journal)
    assert markdown == render_journal_markdown(journal)
    for content in (text, markdown):
        assert "1 completed, 1 failed." in content
        assert "Positive muon relaxation failed" in content
        assert "SCF did not converge." in content
        assert "Positive muon relaxation completed" not in content
        assert "-12.3456" not in content


def _dismissal(job_id, label: str, when: datetime, **parameters) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=when,
        action="job_dismissed",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        parameters={"job_label": label, "row_label": label, **parameters},
        output_entity_ids=[job_id],
        job_id=job_id,
    )


def test_dismissals_in_a_row_fold_into_one_card() -> None:
    job_ids = [uuid4() for _ in range(5)]
    records = [
        _dismissal(job_id, f"Site {n}", _at(9) + timedelta(milliseconds=n))
        for n, job_id in enumerate(job_ids, start=1)
    ]

    entries = build_journal("Dismissed", records).days[0].entries

    assert len(entries) == 1
    assert entries[0].title == "Calculations dismissed"
    assert entries[0].stamp_kind == "milestone"
    assert entries[0].workflow_label == "Muon Sites > Relaxations"
    assert entries[0].body == (
        "Dismissed 5 calculations from the Job Dashboard: Site 1, Site 2, Site 3, and 2 more."
    )
    assert entries[0].linked_entity_ids == tuple(job_ids)
    assert entries[0].linked_job_id is None


def test_dismissals_split_at_another_entry_and_at_a_new_day() -> None:
    other = ProvenanceRecord(
        timestamp=_at(10),
        action="set_recommended_xc_functional",
        parameters={"recommended_xc_functional": "PBE"},
    )
    records = [
        _dismissal(uuid4(), "Site 1", _at(9)),
        other,
        _dismissal(uuid4(), "Site 2", _at(11)),
        _dismissal(uuid4(), "Site 3", _at(9, day=22)),
    ]

    journal = build_journal("Split", records)

    assert _titles(journal) == [
        "Calculation dismissed",
        "Default XC functional set",
        "Calculation dismissed",
        "Calculation dismissed",
    ]
    assert len(journal.days) == 2


def test_dismissals_from_several_workflows_name_no_single_workflow() -> None:
    first = _dismissal(uuid4(), "Site 1", _at(9), charge_state="positive_muon")
    second = _dismissal(uuid4(), "Site 1", _at(9), charge_state="muonium")
    third = _dismissal(uuid4(), "relax_1", _at(9))
    third.workflow_stage = WorkflowStage.PRISTINE_RELAXATION

    entry = build_journal("Mixed", [first, second, third]).days[0].entries[0]

    assert entry.workflow_label is None
    assert entry.body == (
        "Dismissed 3 calculations from the Job Dashboard: Site 1 (positive muon), "
        "Site 1 (muonium), relax_1."
    )


def _only_entry(*records: ProvenanceRecord):
    return build_journal("Details", records).days[0].entries[0]


def _details_record(action: str, stage: WorkflowStage | None = None, **parameters: object):
    return ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 30, 15, tzinfo=UTC),
        action=action,
        workflow_stage=stage,
        parameters=parameters,
    )


def test_every_entry_details_give_the_exact_local_time() -> None:
    entry = _only_entry(_details_record("import_structure", WorkflowStage.MUON_GENERATION))
    local = entry.timestamp.astimezone()

    assert local.strftime("%A %d %B %Y at %H:%M:%S") in entry_details(entry).exact_time
    assert entry_meta_text(entry) == f"Muon Sites > Generation · {local.strftime('%H:%M')}"


def test_an_entry_without_a_workflow_has_only_its_time_in_the_header() -> None:
    entry = _only_entry(_details_record("set_active_host_structure"))

    assert entry_meta_text(entry) == entry.timestamp.astimezone().strftime("%H:%M")
    assert entry.route is None
    assert entry.open_label is None


def test_convergence_details_give_shared_parameters_and_the_sweep() -> None:
    entry = _only_entry(
        _details_record(
            "configure_convergence_cutoff",
            WorkflowStage.CONVERGENCE_CUTOFF,
            configuration={
                "shared_params": {"spin_polarized": False, "xc_functional": "PBE"},
                "sweep_values": [300.0, 400.0, 800.0],
            },
            simulation_cell_mode="unit_cell",
        )
    )

    assert entry_details(entry).lines == (
        "Unit cell · not spin polarised · PBE",
        "3 cutoff values: 300 eV to 800 eV",
    )
    assert entry.route == "convergence_cutoff"
    assert entry.open_label == "Open in Convergence Testing > Cutoff Energy"


def test_kpoint_sweep_details_name_the_grids_and_legacy_cutoff_records_still_read() -> None:
    kpoint = _only_entry(
        _details_record(
            "configure_convergence_kpoint",
            WorkflowStage.CONVERGENCE_KPOINT,
            configuration={"sweep_values": [[1, 1, 1], [4, 4, 6]]},
        )
    )
    legacy = _only_entry(
        _details_record(
            "configure_convergence_cutoff",
            WorkflowStage.CONVERGENCE_CUTOFF,
            configuration={"cutoff_energies": [500.0]},
        )
    )

    assert entry_details(kpoint).lines == ("2 grid values: 1×1×1 to 4×4×6",)
    assert entry_details(legacy).lines == ("1 cutoff value: 500 eV",)


def test_configuration_details_collapse_a_long_row_list_and_keep_only_shared_values() -> None:
    rows = [
        {
            "label": f"Site {n}",
            "charge_state": "positive_muon",
            "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
            "parameter_values": {
                "spin_polarized": True,
                "xc_functional": "PBE",
                "cut_off_energy": {"unit": "eV", "value": 600.0},
                "kpoint_mp_grid": [4, 4, 6],
                "task": "GEOMETRYOPTIMIZATION" if n else "SINGLEPOINT",
            },
        }
        for n in range(5)
    ]
    entry = _only_entry(
        _details_record(
            "configure_muon_relaxation",
            WorkflowStage.MUON_RELAXATION,
            configuration={"rows": rows},
        )
    )

    assert entry_details(entry).lines == (
        "Supercell 2×2×2 · spin polarised · PBE · 600 eV · 4×4×6",
        "5 rows: Site 0, Site 1, Site 2, and 2 more",
    )


def test_configuration_details_omit_a_value_the_rows_disagree_on_and_show_a_skewed_cell() -> None:
    entry = _only_entry(
        _details_record(
            "configure_pristine_relaxation",
            WorkflowStage.PRISTINE_RELAXATION,
            configuration={
                "rows": [
                    {
                        "label": "a",
                        "supercell_matrix": [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
                        "parameter_values": {"xc_functional": "PBE"},
                    },
                    {
                        "label": "b",
                        "supercell_matrix": [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
                        "parameter_values": {"xc_functional": "LDA"},
                    },
                ]
            },
        )
    )

    assert entry_details(entry).lines == ("Supercell [1 1 0; 0 1 0; 0 0 1]", "2 rows: a, b")


def test_configuration_details_read_the_legacy_row_parameter_key() -> None:
    entry = _only_entry(
        _details_record(
            "configure_pristine_relaxation",
            WorkflowStage.PRISTINE_RELAXATION,
            configuration={"rows": [{"label": "a", "params": {"xc_functional": "PBE"}}]},
        )
    )

    assert entry_details(entry).lines == ("PBE", "1 row: a")


def test_quantum_and_barrier_details_count_their_sources() -> None:
    entry = _only_entry(
        _details_record(
            "configure_quantum_corrections",
            WorkflowStage.QUANTUM_CORRECTIONS,
            configuration={"sources": [{"label": "Site 1"}]},
        )
    )

    assert entry_details(entry).lines == ("1 source: Site 1",)
    assert entry.route == "quantum_corrections"


def test_hyperfine_configuration_renders_counts_and_attaches_details_to_batches() -> None:
    timestamp = datetime(2026, 4, 21, 9, 0, tzinfo=UTC)
    single_config = ProvenanceRecord(
        timestamp=timestamp,
        action="configure_hyperfine_coupling",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        parameters={
            "configuration": {
                "sources": [{"key": "a", "label": "Site 1"}],
                "shared_params": {
                    "xc_functional": "PBE",
                    "cut_off_energy": 600,
                    "kpoint_mp_grid": [2, 2, 2],
                },
            }
        },
    )
    plural_config = ProvenanceRecord(
        timestamp=timestamp + timedelta(minutes=1),
        action="configure_hyperfine_coupling",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        parameters={
            "configuration": {
                "sources": [
                    {"key": "a", "label": "Site 1"},
                    {"key": "b", "label": "Site 2"},
                ],
                "shared_params": {
                    "xc_functional": "PBE",
                    "cut_off_energy": 700,
                    "kpoint_mp_grid": [3, 3, 3],
                },
            }
        },
    )
    job_id = uuid4()
    submission = ProvenanceRecord(
        timestamp=timestamp + timedelta(minutes=2),
        action="submit_jobs",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        parameters={
            "execution_target": "local",
            "job_count": 1,
            "jobs": [
                {
                    "job_id": str(job_id),
                    "label": "hyperfine_Site_1",
                    "row_label": "Site 1",
                    "num_processes": 4,
                }
            ],
        },
    )

    journal = build_journal("Hyperfine", [single_config, plural_config, submission])
    entries = [entry for day in journal.days for entry in day.entries]

    assert [
        (entry.title, entry.body, entry.workflow_label, entry.route) for entry in entries[:2]
    ] == [
        (
            "Hyperfine Coupling configured",
            "Prepared hyperfine calculations for 1 relaxed muon site.",
            "Hyperfine Coupling",
            "hyperfine_coupling",
        ),
        (
            "Hyperfine Coupling configured",
            "Prepared hyperfine calculations for 2 relaxed muon sites.",
            "Hyperfine Coupling",
            "hyperfine_coupling",
        ),
    ]
    assert entry_details(entries[0]).lines == ("PBE · 600 eV · 2×2×2", "1 source: Site 1")
    assert entry_details(entries[1]).lines == (
        "PBE · 700 eV · 3×3×3",
        "2 sources: Site 1, Site 2",
    )
    assert entry_details(entries[2]).lines == ("PBE · 700 eV · 3×3×3",)


def test_adopted_default_details_give_thresholds_and_functional() -> None:
    entry = _only_entry(
        _details_record(
            "set_recommended_cutoff",
            WorkflowStage.CONVERGENCE_CUTOFF,
            recommended_cutoff_energy=600.0,
            recommended_cutoff_method="converged",
            recommended_cutoff_energy_threshold=0.001,
            recommended_cutoff_force_threshold=0.05,
            recommended_cutoff_xc_functional="PBE",
        )
    )

    assert entry_details(entry).lines == (
        "Energy within 0.001 eV/atom · Max force within 0.05 eV/Å · Functional PBE",
    )


def test_generation_details_give_inputs_and_seed() -> None:
    entry = _only_entry(
        _details_record(
            "generate_candidates",
            WorkflowStage.MUON_GENERATION,
            generation_run={
                "id": str(uuid4()),
                "method": "random",
                "parameters": {"min_muon_muon": 1.5, "min_muon_atom": 1.0},
                "seed": 418273,
                "site_ids": [str(uuid4())],
            },
        )
    )

    (line,) = entry_details(entry).lines
    assert "at least 1.5 Å from the other starts" in line
    assert "The random seed was 418273." in line
    assert entry.route == "muon_candidates"


def test_generation_details_of_an_older_record_are_only_the_time() -> None:
    entry = _only_entry(generation_record(9))

    assert entry_details(entry).lines == ()


def test_relaxation_import_details_list_skipped_runs_and_conflicts() -> None:
    entry = _only_entry(
        _details_record(
            "import_legacy_relaxations",
            WorkflowStage.MUON_RELAXATION,
            source_folder="/data/old",
            imported_sites=[{"label": "Site 1", "conflicts": ["CUT_OFF_ENERGY: two values."]}],
            skipped=[{"site_index": 3, "reason": "No output file."}],
        )
    )

    assert entry_details(entry).lines == (
        "Source folder /data/old",
        "Skipped run 3: No output file.",
        "Site 1: CUT_OFF_ENERGY: two values.",
    )


def _muon_batch(job_ids: list, *, num_processes: list[int]) -> list[ProvenanceRecord]:
    timestamp = datetime(2026, 4, 21, 9, 0, tzinfo=UTC)
    return [
        ProvenanceRecord(
            timestamp=timestamp,
            action="configure_muon_relaxation",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            parameters={
                "configuration": {
                    "rows": [
                        {
                            "label": "Site 1",
                            "charge_state": "positive_muon",
                            "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                            "parameter_values": {"spin_polarized": True},
                        },
                        {
                            "label": "Site 2",
                            "charge_state": "positive_muon",
                            "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                            "parameter_values": {"spin_polarized": True},
                        },
                        {
                            "label": "Site 1",
                            "charge_state": "muonium",
                            "supercell_matrix": [[3, 0, 0], [0, 3, 0], [0, 0, 3]],
                            "parameter_values": {"spin_polarized": False},
                        },
                    ]
                }
            },
        ),
        ProvenanceRecord(
            timestamp=timestamp + timedelta(minutes=1),
            action="submit_jobs",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            parameters={
                "execution_target": "local",
                "job_count": len(job_ids),
                "charge_state": "positive_muon",
                "jobs": [
                    {
                        "job_id": str(job_id),
                        "label": f"Site {n + 1}",
                        "row_label": f"Site {n + 1}",
                        "charge_state": "positive_muon",
                        "num_processes": processes,
                    }
                    for n, (job_id, processes) in enumerate(zip(job_ids, num_processes))
                ],
            },
        ),
    ]


def _batch_outcome(action: str, job_id, minute: int, **parameters: object) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, minute, tzinfo=UTC),
        action=action,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        parameters=parameters,
        job_id=job_id,
    )


def test_batch_details_give_shared_parameters_and_energies_relative_to_the_minimum() -> None:
    job_ids = [uuid4(), uuid4()]
    records = [
        *_muon_batch(job_ids, num_processes=[8, 8]),
        _batch_outcome(
            "job_completed",
            job_ids[0],
            5,
            result_total_energy=-100.0,
            result_max_force=0.01234,
            warnings_count=2,
        ),
        _batch_outcome("job_completed", job_ids[1], 6, result_total_energy=-100.25),
    ]
    entry = build_journal("Batch", records).days[0].entries[1]

    assert entry.card_summary == "2 sites on this computer, 8 processes each · 2 of 2 completed"
    details = entry_details(entry)
    # The muonium row of Site 1 is not in this positive-muon batch.
    assert details.lines == ("Supercell 2×2×2 · spin polarised",)
    assert details.job_table.headers == (
        "Site",
        "Status",
        "ΔE (meV)",
        "Max force (eV/Å)",
        "Warnings",
    )
    assert details.job_table.rows == (
        ("Site 1", "Completed", "250.0", "0.0123", "2"),
        ("Site 2", "Completed", "0.0", "—", "—"),
    )
    assert entry.open_label == "Open in Muon Sites > Relaxations"


def test_batch_details_of_a_failure_and_an_unfinished_job() -> None:
    job_ids = [uuid4(), uuid4()]
    records = [
        *_muon_batch(job_ids, num_processes=[8, 16]),
        _batch_outcome("job_failed", job_ids[0], 5, error_message="SCF did not converge"),
    ]
    entry = build_journal("Batch", records).days[0].entries[1]

    assert entry.card_summary == "2 sites on this computer, 8 to 16 processes · 1 of 2 failed"
    details = entry_details(entry)
    assert "Site 1: SCF did not converge." in details.lines
    # No job has an energy, so there is nothing to compare: no ΔE column.
    assert details.job_table.headers == ("Site", "Status", "Max force (eV/Å)", "Warnings")
    assert details.job_table.rows == (
        ("Site 1", "Failed", "—", "—"),
        ("Site 2", "Submitted", "—", "—"),
    )


def test_a_batch_says_nothing_about_configuration_rows_it_did_not_run() -> None:
    job_id = uuid4()
    records = _muon_batch([job_id], num_processes=[8])
    records[1].parameters["jobs"][0]["row_label"] = "Another site"

    entry = build_journal("Batch", records).days[0].entries[1]

    assert entry_details(entry).lines == ()


def test_a_batch_without_a_configuration_has_only_its_table() -> None:
    job_id = uuid4()
    entry = _only_entry(
        _details_record(
            "submit_jobs",
            WorkflowStage.UEP,
            execution_target="local",
            jobs=[{"job_id": str(job_id), "label": "uep_1", "num_processes": 1}],
        )
    )

    assert entry.card_summary == "1 job on this computer, 1 process"
    assert entry_details(entry).lines == ()
    assert entry_details(entry).job_table.headers[0] == "Calculation"


def _stage_batch(stage: WorkflowStage, energies: list[float | None]) -> list[ProvenanceRecord]:
    """A batch of ``stage`` whose jobs completed with ``energies`` and a max force."""

    job_ids = [uuid4() for _ in energies]
    submission = _details_record(
        "submit_jobs",
        stage,
        execution_target="local",
        jobs=[
            {"job_id": str(job_id), "label": f"job_{n}", "num_processes": 1}
            for n, job_id in enumerate(job_ids, start=1)
        ],
    )
    outcomes = [
        ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 10, minute, tzinfo=UTC),
            action="job_completed",
            workflow_stage=stage,
            parameters={"result_total_energy": energy, "result_max_force": 0.0051},
            job_id=job_id,
        )
        for minute, (job_id, energy) in enumerate(zip(job_ids, energies, strict=True))
    ]
    return [submission, *outcomes]


@pytest.mark.parametrize(
    "stage",
    [
        WorkflowStage.CONVERGENCE_CUTOFF,
        WorkflowStage.CONVERGENCE_KPOINT,
        WorkflowStage.UEP,
        WorkflowStage.HYPERFINE_COUPLING,
        WorkflowStage.QUANTUM_CORRECTIONS,
        WorkflowStage.ENERGY_BARRIERS,
        None,
    ],
)
def test_a_batch_that_is_not_a_relaxation_gives_only_status_and_warnings(stage) -> None:
    entry = _only_entry(*_stage_batch(stage, [-100.0, -100.25]))

    table = entry_details(entry).job_table
    assert table.headers == ("Calculation", "Status", "Warnings")
    assert table.rows == (("job_1", "Completed", "—"), ("job_2", "Completed", "—"))


@pytest.mark.parametrize(
    "stage", [WorkflowStage.PRISTINE_RELAXATION, WorkflowStage.MUON_RELAXATION]
)
def test_a_relaxation_batch_compares_energies_only_when_two_jobs_have_one(stage) -> None:
    one = entry_details(_only_entry(*_stage_batch(stage, [-100.0]))).job_table
    assert one.headers[1:] == ("Status", "Max force (eV/Å)", "Warnings")
    assert one.rows[0][1:] == ("Completed", "0.0051", "—")

    one_of_two = entry_details(_only_entry(*_stage_batch(stage, [-100.0, None]))).job_table
    assert one_of_two.headers[1:] == ("Status", "Max force (eV/Å)", "Warnings")

    two = entry_details(_only_entry(*_stage_batch(stage, [-100.0, -100.25, None]))).job_table
    assert two.headers[1:] == ("Status", "ΔE (meV)", "Max force (eV/Å)", "Warnings")
    assert [row[2] for row in two.rows] == ["250.0", "0.0", "—"]


def test_comparison_table_entry_opens_the_table_and_older_records_have_no_link() -> None:
    table_id = uuid4()
    linked = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action="create_comparison_table",
        parameters={"table_label": "Comparison 1", "dft_structure_count": 1},
        output_entity_ids=[table_id, uuid4()],
    )
    entry = _only_entry(linked)

    assert entry.route == f"pristine_relaxation/comparison/{table_id}"
    assert entry.open_label == "Open in 'Comparison 1'"
    assert _only_entry(_details_record("create_comparison_table")).route is None


def test_an_imported_structure_opens_the_host_structure_page() -> None:
    entry = _only_entry(_details_record("import_structure", WorkflowStage.MUON_GENERATION))

    assert entry.route == "host_structure"
    assert entry.open_label == "Open in Host Structure"


def test_dismissals_from_several_workflows_have_no_link() -> None:
    records = [
        _details_record("job_dismissed", WorkflowStage.UEP, job_label="a"),
        _details_record("job_dismissed", WorkflowStage.PRISTINE_RELAXATION, job_label="b"),
    ]

    assert _only_entry(*records).route is None
    assert _only_entry(records[0]).route == "uep"


def test_exports_stay_the_short_summary(tmp_path: Path) -> None:
    job_id = uuid4()
    journal = build_journal(
        "Export",
        [
            *_muon_batch([job_id], num_processes=[8]),
            _batch_outcome("job_completed", job_id, 5, result_total_energy=-100.0),
        ],
    )

    for text in (render_journal_text(journal), render_journal_markdown(journal)):
        assert "Submitted 1 job to run on this computer: Site 1. 1 of 1 completed." in text
        assert "Supercell" not in text
        assert "meV" not in text
        assert "processes" not in text


# --- findings ------------------------------------------------------------------


def _finding_entry(action: str, stage: WorkflowStage, **parameters: object):
    record = ProvenanceRecord(action=action, workflow_stage=stage, parameters=parameters)
    entries = build_journal("Study", [record]).days[0].entries
    assert len(entries) == 1
    return entries[0]


def test_a_uep_minima_entry_gives_the_count_and_the_lowest_position() -> None:
    entry = _finding_entry(
        "uep_minima_found",
        WorkflowStage.UEP,
        job_label="uep_source",
        start_count=20,
        includes_zpe=True,
        grouping={"clustering_method": "legacy_cartesian_hier", "threshold_ang": 0.2},
        minima=[
            {"size": 12, "fractional_position": [0, 0.5, 0], "minimum_energy_eV": -1.5},
            {"size": 5, "fractional_position": [0.5, 0, 0.25], "minimum_energy_eV": -1.388},
            {"size": 3, "fractional_position": [0.1, 0.2, 0.3], "minimum_energy_eV": None},
        ],
    )

    assert entry.title == "UEP minima found"
    assert entry.stamp_kind == "success"
    assert entry.body == "UEP: 3 distinct sites; lowest at (0.000, 0.500, 0.000)"
    assert entry.open_label == "Open in UEP"
    details = entry_details(entry)
    assert details.lines == (
        "Batch search of uep_source",
        "20 optimised starts grouped",
        "Grouped within 0.2 Å",
        "Energies include the zero-point energy",
    )
    assert details.job_table.headers == ("Site", "Position", "Starts", "ΔE (meV)")
    assert details.job_table.rows == (
        ("1", "(0.000, 0.500, 0.000)", "12", "0.0"),
        ("2", "(0.500, 0.000, 0.250)", "5", "112.0"),
        ("3", "(0.100, 0.200, 0.300)", "3", "—"),
    )


def test_a_uep_minima_entry_names_the_grouping_and_what_it_left_out() -> None:
    entry = _finding_entry(
        "uep_minima_found",
        WorkflowStage.UEP,
        job_label="uep_source",
        start_count=12,
        excluded_count=2,
        grouping={"clustering_method": "symmetry_distance", "threshold_ang": 0.25},
        minima=[{"size": 10, "fractional_position": [0, 0.5, 0.25], "minimum_energy_eV": -16.0}],
    )

    assert entry_details(entry).lines == (
        "Batch search of uep_source",
        "12 optimised starts grouped",
        "Grouped by symmetry within 0.25 Å",
        "2 results left out as failed or not a minimum",
    )


def test_one_uep_minimum_is_singular_and_an_unknown_method_is_not_shown() -> None:
    entry = _finding_entry(
        "uep_minima_found",
        WorkflowStage.UEP,
        job_label="uep_source",
        grouping={"clustering_method": "a_future_method"},
        minima=[{"size": 1, "fractional_position": [0, 0, 0], "minimum_energy_eV": -1.0}],
    )

    assert entry.body == "UEP: 1 distinct site; lowest at (0.000, 0.000, 0.000)"
    assert entry_details(entry).lines == ("Batch search of uep_source",)


def test_positions_on_cards_are_wrapped_into_the_cell_after_rounding() -> None:
    grouped = _finding_entry(
        "sites_grouped",
        WorkflowStage.SITE_ANALYSIS,
        sites=[
            {"wyckoff_label": "4c", "fractional_position": [0.99996, 0.5, -0.0001]},
            {"wyckoff_label": "4d", "fractional_position": [-0.25, 1.5, 0.25]},
        ],
    )
    uep = _finding_entry(
        "uep_minima_found",
        WorkflowStage.UEP,
        job_label="uep_source",
        minima=[{"size": 1, "fractional_position": [1.0, 0.5, 0], "minimum_energy_eV": -1.0}],
    )
    anchor = _muon_sites_record(
        "cluster_candidate_positions",
        parameters={"anchor_fractional": [1.00001, -0.5, 0.25]},
        output_entity_ids=[uuid4()],
    )

    assert [row[1] for row in entry_details(grouped).job_table.rows] == [
        "(0.000, 0.500, 0.000)",
        "(0.750, 0.500, 0.250)",
    ]
    assert uep.body == "UEP: 1 distinct site; lowest at (0.000, 0.500, 0.000)"
    assert (
        "anchor (0.0000, 0.5000, 0.2500)"
        in build_journal("Starts", [anchor]).days[0].entries[0].body
    )


def test_a_sites_grouped_entry_names_the_lowest_two_sites() -> None:
    entry = _finding_entry(
        "sites_grouped",
        WorkflowStage.SITE_ANALYSIS,
        workspace_name="Mu+ sites",
        site_count=10,
        distinct_site_count=4,
        charge_state_label="positive muon",
        grouping_summary="Connected components within 0.25 Å",
        sites=[
            {
                "cluster_index": 2,
                "wyckoff_label": "4c",
                "fractional_position": [0, 0.5, 0],
                "relative_energy_ev": 0.0,
            },
            {
                "cluster_index": 1,
                "wyckoff_label": "",
                "fractional_position": [0.25, 0.25, 0.25],
                "relative_energy_ev": 0.112,
            },
        ],
    )

    assert entry.title == "Relaxed sites grouped"
    assert entry.body == "Positive muon: 4 distinct sites; lowest 4c, next site 1 +112 meV"
    details = entry_details(entry)
    assert details.lines == (
        "Grouped 10 relaxed sites in 'Mu+ sites'",
        "Connected components within 0.25 Å",
    )
    assert details.job_table.rows == (
        ("4c", "(0.000, 0.500, 0.000)", "0.0"),
        ("site 1", "(0.250, 0.250, 0.250)", "112.0"),
    )


def test_a_sites_grouped_entry_with_one_site_and_no_charge_state() -> None:
    entry = _finding_entry(
        "sites_grouped",
        WorkflowStage.SITE_ANALYSIS,
        distinct_site_count=1,
        sites=[{"cluster_index": 1, "wyckoff_label": "2a", "fractional_position": [0, 0, 0]}],
    )

    assert entry.body == "1 distinct site; lowest 2a"


def test_a_field_entry_gives_the_size_terms_and_table() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c",
        owner_title="Magnetic Fields",
        terms=["dipolar", "contact"],
        estimate=False,
        applied_field_T=[0.0, 0.0, 0.1],
        results=[
            {
                "site_label": "Mu 1",
                "muon_position": [0, 0.5, 0],
                "magnitude_T": 0.42,
                "total_T": [0.0, 0.0, 0.42],
            }
        ],
    )

    assert entry.title == "Magnetic field calculated"
    assert entry.body == "Field at 4c: 0.4200 T (dipolar + contact)"
    details = entry_details(entry)
    assert details.lines == ("On 'Magnetic Fields'", "Applied field (0, 0, 0.1) T")
    assert details.job_table.headers == ("Site", "Position", "|B| (T)", "Field (T)")
    assert details.job_table.rows == (
        ("Mu 1", "(0.000, 0.500, 0.000)", "0.4200", "(0, 0, 0.4200)"),
    )

    grouped_entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c",
        owner_title="Magnetic Fields",
        results=[
            {
                "site_label": "Mu 1 group 1",
                "muon_position": [0.5, 0.0, 0.0],
                "magnitude_T": 0.2002,
                "group_mean_magnitude_T": 0.2001,
                "total_T": [0.0, 0.0, 0.2002],
                "multiplicity": 2,
            }
        ],
    )
    grouped_details = entry_details(grouped_entry)
    assert grouped_details.job_table.rows == (
        ("Mu 1 group 1 (×2)", "(0.500, 0.000, 0.000)", "0.2002", "(0, 0, 0.2002)"),
    )
    assert any("group mean |B| = 0.2001 T" in line for line in grouped_details.lines)


def test_a_field_entry_shows_the_settings_it_recorded() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="distribution",
        site_label="4c",
        owner_title="Helix",
        results=[{"site_label": "Mu 1", "total_rms_T": 0.1}],
        settings={
            "contact_coupling_per_A3": 1.2,
            "contact_neighbours": 2,
            "contact_radius_A": 4.0,
            "supercell": [20, 20, 20],
            "equivalent_sites": True,
            "distortion_corrected": True,
            "phase_samples": 1000,
            "phase_sampling": "montecarlo",
            "phase_sampling_seed": 7,
        },
    )

    assert entry_details(entry).lines == (
        "On 'Helix'",
        "Contact coupling 1.2 Å⁻³, shell of 2 nearest magnetic ions within 4 Å",
        "Supercell 20×20×20 · equivalent sites included · distortion corrected · "
        f"1000 phase samples ({phase_sampling_label('montecarlo')}) · seed 7",
    )


def test_a_field_entry_without_a_contact_coupling_does_not_mention_one() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c",
        owner_title="AFM",
        results=[{"site_label": "Mu 1", "magnitude_T": 0.1}],
        settings={"contact_coupling_per_A3": 0.0, "contact_neighbours": 2, "contact_radius_A": 4.0},
    )

    assert entry_details(entry).lines == ("On 'AFM'",)


def test_a_field_entry_gives_the_range_over_equivalent_sites_and_marks_an_estimate() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="UEP 1",
        owner_title="AFM",
        terms=["dipolar"],
        estimate=True,
        results=[{"magnitude_T": 0.12}, {"magnitude_T": 0.42}],
    )

    assert (
        entry.body
        == "Field at UEP 1: 0.1200 to 0.4200 T (dipolar); estimate at an unrelaxed UEP site"
    )


def test_rounding_noise_in_a_field_vector_reads_as_zero() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="distribution",
        site_label="4c",
        owner_title="Helix",
        results=[{"site_label": "Mu 1", "total_rms_T": 0.1, "mean_T": [-4e-17, 0.02, 7.9e-17]}],
    )

    assert entry_details(entry).job_table.rows[0][3] == "(0, 0.0200, 0)"


def test_a_field_vector_is_given_to_the_decimals_of_its_size() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c site",
        owner_title="Magnetic Fields",
        terms=["dipolar", "Lorentz"],
        results=[
            {
                "site_label": "site 1",
                "muon_position": [1.0, 0.5, 0.9996],
                "magnitude_T": 0.19960213,
                "total_T": [5.539e-06, -4.691e-05, 0.19960212],
            },
            {
                "site_label": "site 2",
                "muon_position": [-0.25, 0.5, 0.0],
                "magnitude_T": 12.3456,
                "total_T": [-0.0042, 7.012, -10.16],
            },
            {
                "site_label": "site 3",
                "muon_position": [0.0, 0.0, 0.0],
                "magnitude_T": 4.2e-05,
                "total_T": [4.2e-05, 1e-12, 0.0],
            },
        ],
    )

    # The summary gives |B| to the same figures as the table.
    assert entry.body == "Field at 4c site: 0.00004200 to 12.35 T (dipolar + Lorentz)"
    assert entry_details(entry).job_table.rows == (
        ("site 1", "(0.000, 0.500, 0.000)", "0.1996", "(0, 0, 0.1996)"),
        ("site 2", "(0.750, 0.500, 0.000)", "12.35", "(0, 7.01, -10.16)"),
        ("site 3", "(0.000, 0.000, 0.000)", "0.00004200", "(0.00004200, 0, 0)"),
    )


def test_a_field_of_rounding_noise_reads_zero_and_a_large_one_keeps_four_figures() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c",
        owner_title="AFM",
        applied_field_T=[5e-13, 0.0, 0.0],
        results=[
            {"site_label": "a", "magnitude_T": 5e-13, "total_T": [5e-13, -1e-13, 0.0]},
            {"site_label": "c", "magnitude_T": 2e-10, "total_T": [5e-13, 0.0, 2e-10]},
            {"site_label": "b", "magnitude_T": 12345.6, "total_T": [0.4, -12345.6, 0.0]},
        ],
    )

    assert entry.body == "Field at 4c: 0 to 12350 T"
    assert [row[2:] for row in entry_details(entry).job_table.rows] == [
        ("0", "(0, 0, 0)"),
        ("0.0000000002000", "(0, 0, 0.0000000002000)"),
        ("12350", "(0, -12350, 0)"),
    ]


def test_a_field_keeps_its_trailing_zeros_but_an_applied_field_reads_as_typed() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c",
        owner_title="AFM",
        applied_field_T=[0.0, 0.0, 0.01],
        results=[
            {"site_label": "a", "magnitude_T": 3.1996, "total_T": [0.0, -2.26, 2.2648]},
            {"site_label": "b", "magnitude_T": 0.5, "total_T": [-0.3, 0.4, 0.0]},
            {"site_label": "c", "magnitude_T": 0.2, "total_T": [0.0, 0.0, 0.2]},
        ],
    )

    assert entry.body == "Field at 4c: 0.2000 to 3.200 T"
    details = entry_details(entry)
    assert "Applied field (0, 0, 0.01) T" in details.lines
    assert [row[2:] for row in details.job_table.rows] == [
        ("3.200", "(0, -2.260, 2.265)"),
        ("0.5000", "(-0.3000, 0.4000, 0)"),
        ("0.2000", "(0, 0, 0.2000)"),
    ]


def test_a_field_summary_gives_one_size_to_the_figures_of_the_table() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        site_label="4c",
        owner_title="AFM",
        results=[{"magnitude_T": 0.19960213}, {"magnitude_T": 0.19960999}],
    )

    assert entry.body == "Field at 4c: 0.1996 T"


def test_a_distribution_entry_gives_the_rms_and_any_convergence_warning() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="distribution",
        site_label="4c",
        owner_title="Helix",
        terms=["dipolar"],
        results=[
            {
                "site_label": "Mu 1",
                "total_rms_T": 0.1,
                "mean_T": [0.0, 0.0, 0.0],
                "not_converged": ["Too few samples."],
            }
        ],
    )

    assert entry.body == "RMS field at 4c: 0.1000 T (dipolar)"
    details = entry_details(entry)
    assert "Too few samples." in details.lines
    assert details.job_table.headers[2:] == ("RMS (T)", "Mean field (T)")


def test_a_polarisation_entry_names_the_geometry_sample_and_settings() -> None:
    entry = _finding_entry(
        "polarisation_simulated",
        WorkflowStage.MAGNETIC_FIELD,
        title="Simulation 1",
        site_count=2,
        estimate=False,
        warnings=["A warning."],
        sources=[{"title": "Magnetic Fields", "weight": 1.0}],
        settings={
            "geometry": "zero_field",
            "polycrystalline": True,
            "end_time_us": 10.0,
            "sigma_per_us": 0.2,
            "added_applied_field_T": [0.0, 0.0, 0.01],
        },
    )

    assert entry.title == "Polarisation simulated"
    assert entry.body == "ZF polycrystal simulation from 2 sites"
    assert entry.workflow_label == "Magnetic Fields"
    assert entry.route == "magnetic_fields:polarisation"
    assert entry.open_label == "Open in Magnetic Fields"
    assert entry_details(entry).lines == (
        "Simulation 'Simulation 1'",
        "Fields from 'Magnetic Fields' (weight 1)",
        "End time 10 µs · added field (0, 0, 0.01) T · σ 0.2 µs⁻¹",
        "A warning.",
    )


def test_a_simulation_with_nuclear_widths_shows_them_in_place_of_sigma() -> None:
    entry = _finding_entry(
        "polarisation_simulated",
        WorkflowStage.MAGNETIC_FIELD,
        title="Simulation 3",
        site_count=1,
        settings={"geometry": "zero_field", "sigma_per_us": 0.5, "sigma_from_nuclear_widths": True},
    )

    assert entry_details(entry).lines[-1] == "σ from nuclear widths"


def test_a_field_from_a_row_opens_magnetic_fields() -> None:
    entry = _finding_entry(
        "field_calculated",
        WorkflowStage.MAGNETIC_FIELD,
        kind="commensurate",
        owner="abc",
        owner_title="Helix",
        results=[{"magnitude_T": 0.1}],
    )

    assert entry.route == "magnetic_fields"
    assert entry.open_label == "Open in Magnetic Fields"


def test_a_single_crystal_field_simulation_says_so() -> None:
    entry = _finding_entry(
        "polarisation_simulated",
        WorkflowStage.MAGNETIC_FIELD,
        title="Simulation 2",
        site_count=1,
        settings={"geometry": "transverse", "polycrystalline": False},
    )

    assert entry.body == "TF single-crystal simulation from 1 site"


def test_a_polarisation_entry_formats_lab_frame_applied_field_nuclear_and_dynamics_model() -> None:
    strong = _finding_entry(
        "polarisation_simulated",
        WorkflowStage.MAGNETIC_FIELD,
        title="LF dynamic",
        site_count=4,
        settings={
            "geometry": "longitudinal",
            "applied_field_mT": 100.0,
            "polycrystalline": True,
            "include_nuclear_fields": True,
            "dynamics_model": "strong_collision",
            "collision_rate_per_us": 2.0,
            "end_time_us": 10.0,
        },
    )
    assert strong.body == "LF polycrystal simulation from 4 sites"
    assert (
        entry_details(strong).lines[-1]
        == "End time 10 µs · applied field 100 mT · nuclear dipolar fields · collision rate 2 µs⁻¹"
    )

    phenom = _finding_entry(
        "polarisation_simulated",
        WorkflowStage.MAGNETIC_FIELD,
        title="ZF damped",
        site_count=1,
        settings={
            "geometry": "zero_field",
            "applied_field_mT": 0.0,
            "polycrystalline": True,
            "include_nuclear_fields": False,
            "dynamics_model": "phenomenological",
            "lambda_z_per_us": 0.1,
            "sigma_per_us": 0.3,
            "end_time_us": 5.0,
        },
    )
    assert entry_details(phenom).lines[-1] == "End time 5 µs · λ 0.1 µs⁻¹ · σ 0.3 µs⁻¹"


@pytest.mark.parametrize(
    ("changed", "suffix"),
    [(False, "; ordering unchanged"), (True, "; ordering changed"), (None, "")],
)
def test_a_quantum_entry_gives_the_zpe_and_the_ordering(changed, suffix: str) -> None:
    entry = _finding_entry(
        "quantum_corrected",
        WorkflowStage.QUANTUM_CORRECTIONS,
        site_label="4c",
        charge_state_label="positive muon",
        muon_zpe_total_eV=0.68,
        mode_frequencies_cm=[3100.4, 1200.0],
        mode_widths_A=[0.18, 0.3],
        w1=-0.008,
        warnings=[],
        ordering_changed=changed,
        comparison=[
            {
                "site_label": "4c",
                "relative_energy_eV": 0.0,
                "zpe_eV": 0.68,
                "corrected_energy_eV": 0.0,
            },
            {
                "site_label": "T_A",
                "relative_energy_eV": 0.112,
                "zpe_eV": 0.7,
                "corrected_energy_eV": 0.132,
            },
        ],
    )

    assert entry.title == "Zero-point energy calculated"
    assert entry.stamp_kind == "success"
    assert entry.body == f"ZPE at 4c: 0.680 eV{suffix}"
    details = entry_details(entry)
    assert details.lines == (
        "Positive muon",
        "Muon modes 3100, 1200 cm⁻¹",
        "Zero-point widths 0.18, 0.30 Å",
        "Mode-mixing witness w1 -0.008",
    )
    assert details.job_table.headers == ("Site", "ΔE (eV)", "ZPE (eV)", "Δ(E + ZPE) (eV)")
    assert details.job_table.rows == (
        ("4c", "0.000", "0.680", "0.000"),
        ("T_A", "0.112", "0.700", "0.132"),
    )


def test_a_quantum_entry_gives_a_witness_that_rounds_to_zero_as_the_page_does() -> None:
    entry = _finding_entry(
        "quantum_corrected",
        WorkflowStage.QUANTUM_CORRECTIONS,
        site_label="4c",
        muon_zpe_total_eV=0.68,
        w1=-0.0002,
    )

    assert "Mode-mixing witness w1 0.000" in entry_details(entry).lines


def test_a_quantum_entry_with_a_warning_asks_for_attention_and_one_site_has_no_table() -> None:
    entry = _finding_entry(
        "quantum_corrected",
        WorkflowStage.QUANTUM_CORRECTIONS,
        site_label="4c",
        muon_zpe_total_eV=0.68,
        warnings=["Check the muon mass."],
        comparison=[
            {
                "site_label": "4c",
                "relative_energy_eV": 0.0,
                "zpe_eV": 0.68,
                "corrected_energy_eV": 0.0,
            }
        ],
    )

    assert entry.stamp_kind == "warning"
    details = entry_details(entry)
    assert details.lines == ("Check the muon mass.",)
    assert details.job_table is None


def test_a_quantum_entry_marks_a_zpe_outside_the_ranking_and_a_flagged_row() -> None:
    entry = _finding_entry(
        "quantum_corrected",
        WorkflowStage.QUANTUM_CORRECTIONS,
        site_label="4c",
        muon_zpe_total_eV=0.68,
        zpe_mark="earlier",
        ranking_notes=["This ZPE is from an earlier geometry."],
        not_ranked=["T_B (unconfirmed)"],
        warnings=[],
        comparison=[
            {
                "site_label": "T_A",
                "relative_energy_eV": 0.257,
                "zpe_eV": 0.1,
                "corrected_energy_eV": -0.201,
                "warned": True,
            },
            {
                "site_label": "O",
                "relative_energy_eV": 0.0,
                "zpe_eV": 0.558,
                "corrected_energy_eV": 0.0,
                "warned": False,
            },
        ],
    )

    assert entry.body == "ZPE at 4c: 0.680 eV (earlier)"
    # Being outside the ranking is not a warning about the calculation.
    assert entry.stamp_kind == "success"
    details = entry_details(entry)
    assert details.lines == (
        "This ZPE is from an earlier geometry.",
        "Not ranked: T_B (unconfirmed)",
    )
    assert details.job_table.headers == ("Site", "ΔE (eV)", "ZPE (eV)", "Δ(E + ZPE) (eV)")
    assert details.job_table.rows == (
        ("T_A", "0.257", "0.100 ⚠", "-0.201 ⚠"),
        ("O", "0.000", "0.558", "0.000"),
    )


def test_a_barrier_entry_gives_the_path_and_its_numbers() -> None:
    entry = _finding_entry(
        "barrier_calculated",
        WorkflowStage.ENERGY_BARRIERS,
        job_label="barrier_neb",
        start_label="4c",
        end_label="T_A",
        charge_state_label="positive muon",
        forward_barrier_eV=0.31,
        reverse_barrier_eV=0.21,
        endpoint_delta_eV=0.1,
        num_images=11,
        path_length_ang=2.5,
    )

    assert entry.title == "Energy barrier calculated"
    assert entry.body == "Barrier 4c → T_A: 310 meV"
    assert entry_details(entry).lines == (
        "Positive muon · reverse barrier 210 meV · endpoint ΔE +100 meV · 11 images · "
        "path length 2.5 Å",
    )


def test_a_barrier_entry_with_no_sites_uses_the_job_name() -> None:
    entry = _finding_entry(
        "barrier_calculated",
        WorkflowStage.ENERGY_BARRIERS,
        job_label="barrier_neb",
        forward_barrier_eV=0.31,
    )

    assert entry.body == "Barrier barrier_neb: 310 meV"
    assert entry_details(entry).lines == ()


def test_a_barrier_entry_formats_zero_and_negative_endpoint_delta_in_mev() -> None:
    zero_entry = _finding_entry(
        "barrier_calculated",
        WorkflowStage.ENERGY_BARRIERS,
        job_label="sym_hop",
        forward_barrier_eV=0.125,
        endpoint_delta_eV=0.0,
    )
    negative_entry = _finding_entry(
        "barrier_calculated",
        WorkflowStage.ENERGY_BARRIERS,
        job_label="downhill_hop",
        forward_barrier_eV=0.125,
        endpoint_delta_eV=-0.05,
    )

    assert entry_details(zero_entry).lines == ("endpoint ΔE 0 meV",)
    assert entry_details(negative_entry).lines == ("endpoint ΔE \N{MINUS SIGN}50 meV",)


def test_a_hyperfine_entry_gives_the_site_and_its_coupling() -> None:
    entry = build_journal("Study", [hyperfine_record(_at(10))]).days[0].entries[0]

    assert entry.title == "Hyperfine coupling calculated"
    assert entry.stamp_kind == "success"
    assert entry.is_finding
    assert entry.workflow_label == "Hyperfine Coupling"
    assert entry.open_label == "Open in Hyperfine Coupling"
    assert entry.body == (
        "Hyperfine coupling at 24d · site 1: A_iso 512.34 MHz, contact field 0.4712 T"
    )
    assert entry_details(entry).lines == (
        "Positive muon",
        "Dipolar principal values -1.23, 0.50, 0.73 MHz",
    )


def test_a_hyperfine_entry_without_a_contact_field_or_dipolar_values_leaves_them_out() -> None:
    entry = _finding_entry(
        "hyperfine_calculated",
        WorkflowStage.HYPERFINE_COUPLING,
        job_label="hyperfine_siteA",
        site_label="siteA",
        isotropic_mhz=-324.2122,
    )

    assert entry.body == "Hyperfine coupling at siteA: A_iso -324.21 MHz"
    assert entry_details(entry).lines == ()


def test_an_older_hyperfine_job_has_no_finding_to_backfill() -> None:
    job_id = uuid4()
    completed = ProvenanceRecord(
        timestamp=_at(11),
        action="job_completed",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        parameters={"job_label": "hyperfine_siteA", "row_label": "24d · site 1"},
        job_id=job_id,
    )

    submission = replace(
        _submission([job_id], hour=10), workflow_stage=WorkflowStage.HYPERFINE_COUPLING
    )

    journal = build_journal("Older", [submission, completed])

    (entry,) = [entry for day in journal.days for entry in day.entries]
    assert entry.workflow_label == "Hyperfine Coupling"
    assert entry.body.endswith("1 of 1 completed.")
    assert not entry.is_finding
    assert findings_only(journal).days == ()


def test_a_pristine_relaxation_entry_gives_what_the_relaxation_did_to_the_cell() -> None:
    entry = build_journal("Study", [pristine_record(_at(10))]).days[0].entries[0]

    assert entry.title == "Pristine relaxation finished"
    assert entry.stamp_kind == "success"
    assert entry.is_finding
    assert entry.workflow_label == "Pristine Relaxation"
    assert entry.open_label == "Open in Pristine Relaxation"
    assert entry.body == "Relaxed cell: a +0.30 %, b +0.30 %, c -0.20 %; space group unchanged"
    assert entry_details(entry).lines == (
        "Pristine relaxation relax_1",
        "a (Å): 4.695 → 4.709 (+0.30 %)",
        "b (Å): 4.695 → 4.709 (+0.30 %)",
        "c (Å): 3.18 → 3.1736 (-0.20 %)",
        "V (Å³): 70.098 → 70.373 (+0.39 %)",
        "RMSD (Å): 0.00412",
        "Max displacement (Å): 0.00631",
    )


def test_a_pristine_relaxation_card_keeps_a_lattice_line_whose_value_reads_differently() -> None:
    # a moves by less than 0.005 %, so the summary leaves it out, but its value
    # reads differently at the table's precision, so its line stays.
    record = pristine_record(_at(10), lattice_after={"a": 4.6951, "c": 3.1736})

    lines = entry_details(build_journal("Study", [record]).days[0].entries[0]).lines

    assert lines[:3] == (
        "Pristine relaxation relax_1",
        "a (Å): 4.695 → 4.6951 (+0.00 %)",
        "c (Å): 3.18 → 3.1736 (-0.20 %)",
    )


def test_a_pristine_relaxation_gives_rmsd_and_displacement_to_three_figures() -> None:
    record = pristine_record(_at(10))
    record.parameters["rmsd_A"] = 0.0100
    record.parameters["max_displacement_A"] = 1.23456e-05

    lines = entry_details(build_journal("Study", [record]).days[0].entries[0]).lines

    # Trailing zeros are kept, so each number shows its three figures.
    assert lines[-2:] == ("RMSD (Å): 0.0100", "Max displacement (Å): 0.0000123")


def _pristine_configuration(timestamp: datetime, labels: list[str]) -> ProvenanceRecord:
    return _configure_record(
        "configure_pristine_relaxation",
        WorkflowStage.PRISTINE_RELAXATION,
        {"rows": [{"label": label} for label in labels]},
        timestamp,
    )


def _pristine_summaries(records: list[ProvenanceRecord]) -> list[str]:
    return [
        entry.card_summary
        for day in build_journal("Study", records).days
        for entry in day.entries
        if entry.is_finding
    ]


def _pristine_launch(timestamp: datetime, row: str) -> tuple[ProvenanceRecord, ProvenanceRecord]:
    """A submission of pristine relaxation ``row`` and its finding an hour later."""

    job_id = uuid4()
    submission = ProvenanceRecord(
        timestamp=timestamp,
        action="submit_jobs",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={
            "execution_target": "local",
            "jobs": [{"job_id": str(job_id), "label": row, "row_label": row}],
        },
    )
    finding = pristine_record(timestamp + timedelta(hours=1))
    finding.parameters["row_label"] = row
    return submission, dataclasses.replace(finding, job_id=job_id)


def test_a_pristine_relaxation_names_its_row_when_its_page_had_more_than_one() -> None:
    first = _pristine_launch(_at(9), "relax_1")
    second = _pristine_launch(_at(12), "relax_2")
    records = [
        _pristine_configuration(_at(8), ["relax_1", "relax_2"]),
        *first,
        # A later configuration of one row is not the one these were launched from.
        _pristine_configuration(_at(11), ["other_host_relax"]),
        _pristine_configuration(_at(11), ["relax_1", "relax_2"]),
        *second,
    ]

    assert _pristine_summaries(records) == [
        "Relaxed cell of relax_1: a +0.30 %, b +0.30 %, c -0.20 %; space group unchanged",
        "Relaxed cell of relax_2: a +0.30 %, b +0.30 %, c -0.20 %; space group unchanged",
    ]


def test_a_pristine_relaxation_launched_from_one_row_does_not_name_it() -> None:
    launch = _pristine_launch(_at(9), "relax_1")
    records = [
        _pristine_configuration(_at(8), ["relax_1"]),
        launch[0],
        # Rows added while it runs do not change the page it was launched from.
        _pristine_configuration(_at(9) + timedelta(minutes=30), ["relax_1", "relax_2"]),
        launch[1],
    ]

    assert _pristine_summaries(records) == [
        "Relaxed cell: a +0.30 %, b +0.30 %, c -0.20 %; space group unchanged"
    ]
    # A finding without a launch on record does not name its row either.
    assert _pristine_summaries(
        [_pristine_configuration(_at(8), ["relax_1", "relax_2"]), pristine_record(_at(10))]
    ) == ["Relaxed cell: a +0.30 %, b +0.30 %, c -0.20 %; space group unchanged"]


def test_a_pristine_relaxation_leaves_out_what_did_not_change_at_the_shown_precision() -> None:
    record = pristine_record(_at(10), lattice_after={"a": 4.6951, "c": 3.1736})

    entry = build_journal("Study", [record]).days[0].entries[0]

    assert entry.body == "Relaxed cell: c -0.20 %; space group unchanged"


def test_a_pristine_relaxation_that_moved_no_lattice_parameter_says_so() -> None:
    record = pristine_record(_at(10), lattice_after={"a": 4.69501})

    entry = build_journal("Study", [record]).days[0].entries[0]

    assert entry.body == "Relaxed cell: lattice unchanged; space group unchanged"


def test_a_fixed_cell_pristine_relaxation_says_cell_fixed() -> None:
    record = pristine_record(_at(10), lattice_after={}, fixed_cell=True)

    entry = build_journal("Study", [record]).days[0].entries[0]

    assert entry.body == "Relaxed cell: cell fixed; space group unchanged"
    assert entry_details(entry).lines == (
        "Pristine relaxation relax_1",
        "Cell unchanged",
        "RMSD (Å): 0.00412",
        "Max displacement (Å): 0.00631",
    )


def test_a_pristine_relaxation_that_lowered_the_symmetry_names_both_space_groups() -> None:
    record = pristine_record(
        _at(10),
        lattice_after={"a": 4.709, "b": 4.68},
        same_space_group=False,
        space_group_after="Pnnm (58)",
    )

    entry = build_journal("Study", [record]).days[0].entries[0]

    assert entry.body == (
        "Relaxed cell: a +0.30 %, b -0.32 %; space group P4₂/mnm (136) → Pnnm (58)"
    )


def test_a_pristine_relaxation_without_a_space_group_leaves_it_out() -> None:
    record = pristine_record(_at(10), same_space_group=None, space_group_after="N/A")

    entry = build_journal("Study", [record]).days[0].entries[0]

    assert entry.body == "Relaxed cell: a +0.30 %, b +0.30 %, c -0.20 %"


def test_an_older_pristine_relaxation_has_no_finding_to_backfill() -> None:
    job_id = uuid4()
    completed = ProvenanceRecord(
        timestamp=_at(11),
        action="job_completed",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={"job_label": "pristine_relax_relax_1", "row_label": "relax_1"},
        job_id=job_id,
    )
    submission = replace(
        _submission([job_id], hour=10), workflow_stage=WorkflowStage.PRISTINE_RELAXATION
    )

    journal = build_journal("Older", [submission, completed])

    (entry,) = [entry for day in journal.days for entry in day.entries]
    assert entry.workflow_label == "Pristine Relaxation"
    assert not entry.is_finding
    assert findings_only(journal).days == ()


def test_findings_export_as_their_summary_line() -> None:
    record = ProvenanceRecord(
        action="barrier_calculated",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        parameters={
            "job_label": "b",
            "start_label": "4c",
            "end_label": "T_A",
            "forward_barrier_eV": 0.31,
            "reverse_barrier_eV": 0.21,
        },
    )

    text = render_journal_text(build_journal("Study", [record]))

    assert "Barrier 4c → T_A: 310 meV" in text
    assert "reverse barrier" not in text


_FINDING_ACTIONS = (
    ("uep_minima_found", WorkflowStage.UEP),
    ("sites_grouped", WorkflowStage.SITE_ANALYSIS),
    ("group_relaxed_sites", WorkflowStage.SITE_ANALYSIS),
    ("field_calculated", WorkflowStage.MAGNETIC_FIELD),
    ("polarisation_simulated", WorkflowStage.MAGNETIC_FIELD),
    ("quantum_corrected", WorkflowStage.QUANTUM_CORRECTIONS),
    ("barrier_calculated", WorkflowStage.ENERGY_BARRIERS),
    ("hyperfine_calculated", WorkflowStage.HYPERFINE_COUPLING),
    ("pristine_relaxed", WorkflowStage.PRISTINE_RELAXATION),
)


@pytest.mark.parametrize(("action", "stage"), _FINDING_ACTIONS, ids=lambda value: str(value))
def test_every_finding_entry_is_marked_as_a_finding(action: str, stage: WorkflowStage) -> None:
    entries = build_journal("Study", [ProvenanceRecord(action=action, workflow_stage=stage)])

    assert [entry.is_finding for day in entries.days for entry in day.entries] == [True]


def test_routine_entries_are_not_findings() -> None:
    job_id = uuid4()
    records = [
        generation_record(9),
        _submission([job_id], hour=10),
        _outcome("job_failed", job_id, hour=11),
        ProvenanceRecord(
            timestamp=_at(12),
            action="set_recommended_xc_functional",
            parameters={"recommended_xc_functional": "PBE"},
        ),
    ]

    entries = [entry for day in build_journal("Study", records).days for entry in day.entries]

    assert len(entries) >= 4
    assert not any(entry.is_finding for entry in entries)


def test_findings_only_keeps_the_findings_in_order_and_drops_days_without_one() -> None:
    def local(hour: int, day: int) -> datetime:
        return datetime(2026, 4, day, hour).astimezone()

    def generation(hour: int, day: int) -> ProvenanceRecord:
        return dataclasses.replace(generation_record(hour, day=day), timestamp=local(hour, day))

    def barrier(hour: int, day: int) -> ProvenanceRecord:
        return barrier_record(local(hour, day), end=f"T_{hour}", forward_barrier_eV=0.3)

    records = [
        generation(9, 20),
        barrier(9, 21),
        generation(10, 21),
        barrier(11, 21),
        generation(9, 22),
    ]
    journal = build_journal("Study", records)

    findings = findings_only(journal)

    assert findings.project_name == "Study"
    assert [day.date_label for day in findings.days] == ["Tuesday 21 April 2026"]
    assert [entry.card_summary for entry in findings.days[0].entries] == [
        "Barrier 4c → T_9: 300 meV",
        "Barrier 4c → T_11: 300 meV",
    ]
    # An export of the findings stays oldest first.
    text = render_journal_text(findings)
    assert text.index("T_9") < text.index("T_11")
    assert "Muon sites generated" not in text
    assert findings_only(build_journal("Study", [generation_record(9)])).days == ()


def test_a_saved_record_of_zero_muon_relaxations_shows_no_entry() -> None:
    from mufinder.domain.enums import WorkflowStage
    from mufinder.domain.models import ProvenanceRecord
    from mufinder.services.journal import build_journal

    record = ProvenanceRecord(
        action="configure_muon_relaxation",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        actor="user",
        parameters={"configuration": {"rows": []}},
    )

    assert not build_journal("Test", [record]).days


def _imported_removal_body(**parameters: object) -> str:
    record = ProvenanceRecord(
        action="remove_imported_relaxations",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        actor="user",
        description="Removed imported relaxations",
        parameters={"labels": ["a", "b", "c"], "deleted_files": True, **parameters},
    )
    return build_journal("Test", [record]).days[0].entries[0].body


def test_a_removal_that_deleted_every_folder_says_so() -> None:
    body = _imported_removal_body(directories=["/p/a", "/p/b"], kept_directories=[])

    assert "Their job directories were deleted" in body


def test_a_removal_that_kept_every_folder_says_the_files_stay() -> None:
    body = _imported_removal_body(directories=[], kept_directories=["/p/a"])

    assert "Their files stay" in body
    assert "deleted" not in body


def test_a_partly_shared_removal_names_each_folder() -> None:
    body = _imported_removal_body(directories=["/p/a", "/p/b"], kept_directories=["/p/c"])

    assert "Deleted folders 'a' and 'b'" in body
    assert "Kept folder 'c', because another import uses it." in body
    assert "Their" not in body


def test_a_removal_that_could_not_delete_a_folder_does_not_claim_it_went() -> None:
    body = _imported_removal_body(
        directories=["/p/a"], kept_directories=[], undeleted_directories=["/p/b"]
    )

    assert "Deleted folder 'a'" in body
    assert "Could not delete folder 'b'." in body
    assert "Their job directories were deleted" not in body


def test_a_removal_that_found_no_folder_claims_nothing_about_one() -> None:
    assert _imported_removal_body(directories=[], kept_directories=[]).endswith("the project.")


def test_a_removal_keeping_its_files_claims_none_went() -> None:
    body = _imported_removal_body(deleted_files=False, directories=["/p/a"], kept_directories=[])

    assert body.endswith("the project.")


def test_a_record_from_before_folders_were_listed_still_says_they_went() -> None:
    assert "Their job directories were deleted" in _imported_removal_body()


def _one_imported_removal_body(**parameters: object) -> str:
    record = ProvenanceRecord(
        action="remove_imported_relaxations",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        actor="user",
        description="Removed an imported relaxation",
        parameters={"labels": ["a"], "deleted_files": True, **parameters},
    )
    return build_journal("Test", [record]).days[0].entries[0].body


def test_a_removal_of_one_relaxation_is_singular() -> None:
    went = _one_imported_removal_body(directories=["/p/a"], kept_directories=[])
    stays = _one_imported_removal_body(directories=[], kept_directories=["/p/a"])

    assert "Its job directory was deleted" in went
    assert "Its files stay" in stays


def test_a_removal_lists_its_folders_in_order() -> None:
    body = _imported_removal_body(directories=["/p/b", "/p/a"], kept_directories=["/p/c"])

    assert "Deleted folders 'a' and 'b'" in body


def test_a_removal_that_left_a_saved_location_alone_says_so() -> None:
    body = _one_imported_removal_body(
        directories=[], kept_directories=[], misplaced_directories=["/elsewhere/a"]
    )

    assert "Its saved location is not its own, so nothing there was touched." in body
    assert "deleted" not in body


def test_a_mixed_removal_says_per_folder_what_happened() -> None:
    body = _imported_removal_body(
        directories=["/p/sound"], kept_directories=[], misplaced_directories=["files/x", "files/y"]
    )

    assert "Deleted folder 'sound', including the archived original input files." in body
    assert (
        "Left folders 'files/x' and 'files/y' untouched, because their saved locations are not "
        "their own."
    ) in body
    assert "Their job directories" not in body


def test_workflow_label_names_each_page_as_the_navigator_does() -> None:
    from mufinder.domain.workflows import STAGE_SPECS
    from mufinder.services.journal import workflow_label
    from mufinder.services.project_summary import WORKFLOW_STAGES, stage_group

    navigator = {
        stage.key: f"{stage_group(stage.group).title} > {stage.title}"
        if stage.group
        else stage.title
        for stage in WORKFLOW_STAGES
    }
    for stage, spec in STAGE_SPECS.items():
        if spec.route_key in navigator:
            assert workflow_label(stage) == navigator[spec.route_key]
    assert workflow_label(WorkflowStage.CONVERGENCE_CUTOFF) == "Convergence Testing > Cutoff Energy"
    assert workflow_label(WorkflowStage.MUON_RELAXATION) == "Muon Sites > Relaxations"
    assert workflow_label(WorkflowStage.ENERGY_BARRIERS) == "Energy Barriers"


def test_quantum_corrected_journal_entry_reports_muon_only_scope_and_unrelaxed_estimate() -> None:
    record = ProvenanceRecord(
        action="quantum_corrected",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        parameters={
            "site_label": "4f · TS 1",
            "muon_zpe_total_eV": 0.556,
            "phonon_scope": "muon_only",
            "unrelaxed_estimate": True,
            "hessian_verdict_label": "1 imag (unrelaxed estimate)",
            "w1": 0.0,
        },
    )
    entry = build_journal("Test", [record]).days[0].entries[0]

    assert entry.stamp_kind == "warning"
    assert "Scope: muon only (host atoms frozen)" in entry.detail_lines
    assert "Unrelaxed transition-state pre-screen estimate" in entry.detail_lines
    assert "Hessian verdict: 1 imag (unrelaxed estimate)" in entry.detail_lines
    assert not any(line.startswith("w1 ") for line in entry.detail_lines)


def test_barrier_calculated_journal_entry_preserves_signed_negative_quantum_barrier() -> None:
    record = ProvenanceRecord(
        action="barrier_calculated",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        parameters={
            "start_label": "O_A",
            "end_label": "O_B",
            "forward_barrier_eV": 0.200,
            "forward_quantum_barrier_eV": -0.182,
            "reverse_barrier_eV": 0.200,
            "reverse_quantum_barrier_eV": -0.182,
            "saddle_label": "4f · TS 1",
            "provenance_notes": ["Mixed ZPE scope: combines Full cell and Muon only phonons."],
        },
    )
    entry = build_journal("Test", [record]).days[0].entries[0]

    assert "200 meV (ZPE-corrected \N{MINUS SIGN}182 meV)" in entry.body
    assert "saddle 4f · TS 1" in entry.detail_lines[0]
    assert "reverse ZPE-corrected \N{MINUS SIGN}182 meV" in entry.detail_lines[0]
    assert "Mixed ZPE scope: combines Full cell and Muon only phonons." in entry.detail_lines


def test_transition_state_lifecycle_journal_entries_render_cleanly() -> None:
    records = [
        ProvenanceRecord(
            action="create_transition_state",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            parameters={"site_name": "4f · TS 1", "charge_state": "positive_muon"},
        ),
        ProvenanceRecord(
            action="promote_neb_peak",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            parameters={
                "site_name": "NEB peak 1",
                "charge_state": "positive_muon",
                "peak_image_index": 2,
                "image_count": 5,
            },
        ),
        ProvenanceRecord(
            action="reclassify_stopping_site",
            workflow_stage=WorkflowStage.SITE_ANALYSIS,
            parameters={
                "site_name": "Bridge",
                "charge_state": "muonium",
                "previous_kind": "stopping_site",
                "target_kind": "transition_state",
            },
        ),
        ProvenanceRecord(
            action="nudge_transition_state",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            parameters={
                "site_name": "4f · TS 1",
                "charge_state": "positive_muon",
                "step_ang": 0.1,
                "direction_sign": 1,
            },
        ),
    ]
    entries = build_journal("Test", records).days[0].entries

    assert [entry.title for entry in entries] == [
        "Transition state created",
        "NEB peak promoted to transition state",
        "Site reclassified",
        "Transition state nudged off ridge",
    ]
    assert "4f · TS 1" in entries[0].body
    assert "NEB image 3 of 5" in entries[1].body
    assert (
        "muonium" in entries[2].body and "from stopping site to transition state" in entries[2].body
    )
    assert "transverse imaginary mode" in entries[3].body
