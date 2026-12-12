"""Findings: one record per distinct result, written by the service that holds it."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES, MUONIUM_CHARGE_STATE
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    ProvenanceRecord,
    Result,
    Structure,
)
from mufinder.domain.workflows import PRISTINE_RELAXATION_CALC_TYPE
from mufinder.science.structure_metrics import metric_definitions
from mufinder.persistence.json_store import ProjectStore
from mufinder.services.job_execution_controller import JobExecutionController
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_PAGE_OWNER,
    store_magnetic_field_results,
)
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.services.journal import build_journal, entry_details
from mufinder.services.project_document import pristine_host_structure
from mufinder.services.source_candidates import (
    CompletedPristineJob,
    eligible_quantum_source_candidates,
)
from mufinder.services.structure_comparison import build_comparison_table, comparison_inputs
from mufinder.services.study_findings import (
    FINGERPRINT_KEY,
    SUBJECT_KEY,
    input_fingerprint,
    record_finding,
    record_uep_minima,
)
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
)
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE, HYPERFINE_SET_CALC_TYPE
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE
from tests.support.muon_sites import (
    ClusterSpec,
    add_relaxed_muon_site,
    add_second_charge_state_relaxation,
    clustered_workspace,
    pin_workspace,
    relaxation_job_id,
)
from tests.support.structures import attach_pristine_relaxation_result, host_structure
from tests.support.symmetry_hosts import cof2_host


@pytest.fixture
def service() -> ProjectService:
    return ProjectService()


@pytest.fixture
def document(service: ProjectService, tmp_path: Path) -> ProjectDocument:
    return service.create_project(tmp_path / "findings.mufinder", "Findings")


def _actions(document: ProjectDocument, action: str) -> list[ProvenanceRecord]:
    return [record for record in document.provenance if record.action == action]


# --- the fingerprint -----------------------------------------------------------


def _finding(fingerprint: str, subject: str = "the subject", **fields: object) -> ProvenanceRecord:
    return ProvenanceRecord(
        action="a_finding",
        parameters={SUBJECT_KEY: subject, FINGERPRINT_KEY: fingerprint},
        **fields,
    )


def test_a_repeat_on_the_same_day_is_skipped_and_a_later_day_records_it(document) -> None:
    first = _finding("same")

    assert record_finding(document, first) is True
    assert record_finding(document, _finding("same", timestamp=first.timestamp)) is False
    later = first.timestamp + timedelta(days=1)
    assert record_finding(document, _finding("same", timestamp=later)) is True

    assert len(_actions(document, "a_finding")) == 2


def test_going_back_to_an_earlier_result_is_a_new_finding_so_the_last_is_current(document) -> None:
    now = _finding("A").timestamp

    assert record_finding(document, _finding("A", timestamp=now)) is True
    assert record_finding(document, _finding("B", timestamp=now)) is True
    assert record_finding(document, _finding("A", timestamp=now)) is True
    # A straight repeat of the latest still adds nothing.
    assert record_finding(document, _finding("A", timestamp=now)) is False

    assert [record.parameters[FINGERPRINT_KEY] for record in _actions(document, "a_finding")] == [
        "A",
        "B",
        "A",
    ]


def test_only_the_latest_finding_about_the_same_subject_and_action_counts(document) -> None:
    now = _finding("A").timestamp

    assert record_finding(document, _finding("A", "one", timestamp=now)) is True
    # Another subject's finding in between does not make a repeat new.
    assert record_finding(document, _finding("B", "two", timestamp=now)) is True
    assert record_finding(document, _finding("A", "one", timestamp=now)) is False
    # The same fingerprint about another subject is its own finding.
    assert record_finding(document, _finding("A", "two", timestamp=now)) is True
    other_action = _finding("A", "one", timestamp=now)
    other_action.action = "another_finding"
    assert record_finding(document, other_action) is True


def test_a_finding_reaches_the_project_stream_on_disk(service, document) -> None:
    record_finding(document, _finding("same"))

    reopened = service.load_project(document.project_root)

    assert [record.action for record in reopened.provenance][-1] == "a_finding"


def test_the_fingerprint_is_stable_and_follows_the_inputs() -> None:
    job_id = uuid4()

    assert input_fingerprint(job_id, {"a": 1, "b": [2]}) == input_fingerprint(
        job_id, {"b": [2], "a": 1}
    )
    assert input_fingerprint(job_id, {"a": 1}) != input_fingerprint(job_id, {"a": 2})


# --- UEP batch search ----------------------------------------------------------


def _uep_search(
    *energies: float, starts: tuple[float, ...] = (0.0,), total: float | None = None
) -> dict:
    return {
        "results": [
            {"start_position_ang": [start, 0.0, 0.0], "total_energy_ev": total} for start in starts
        ],
        "grouping": {
            "threshold_ang": 0.25,
            "clustering_method": "symmetry_distance",
            "energy_tolerance_ev": 0.001,
            "clusters": [
                {
                    "cluster_index": index,
                    "size": 2,
                    "member_indexes": [index, index + 1],
                    "representative_fractional_position": [0.0, 0.5, index / 10],
                    "minimum_energy_ev": energy,
                }
                for index, energy in enumerate(energies, start=1)
            ],
        },
    }


def _uep_job(document: ProjectDocument) -> Job:
    job = Job(label="uep_source", workflow_stage=WorkflowStage.UEP, calc_type="uep")
    document.jobs[job.id] = job
    return job


def test_a_new_uep_grouping_records_its_minima_lowest_first(document) -> None:
    job = _uep_job(document)

    assert record_uep_minima(document, job, {}, _uep_search(-1.0, -1.5, starts=(0.0, 1.0)))

    record = _actions(document, "uep_minima_found")[0]
    assert record.workflow_stage == WorkflowStage.UEP
    assert record.job_id == job.id
    assert record.parameters["start_count"] == 2
    assert [row["minimum_energy_eV"] for row in record.parameters["minima"]] == [-1.5, -1.0]
    assert record.parameters["minima"][0]["fractional_position"] == [0.0, 0.5, 0.2]
    assert record.parameters["grouping"] == {
        "clustering_method": "symmetry_distance",
        "threshold_ang": 0.25,
        "energy_tolerance_ev": 0.001,
    }


def test_a_uep_search_is_recorded_under_the_row_its_page_shows(document) -> None:
    job = _uep_job(document)
    unbound = _uep_job(document)
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
        parameters={"job_ids_by_label": {"source_01": str(job.id)}},
    )
    document.calculations[definition.id] = definition

    assert record_uep_minima(document, job, {}, _uep_search(-1.0))
    assert record_uep_minima(document, unbound, {}, _uep_search(-2.0))

    bound_record, unbound_record = _actions(document, "uep_minima_found")
    assert bound_record.parameters["row_label"] == "source_01"
    # A job no row binds any more keeps its own label.
    assert unbound_record.parameters["row_label"] is None
    assert unbound_record.parameters["job_label"] == "uep_source"


def test_a_uep_search_without_a_new_grouping_records_nothing(document) -> None:
    job = _uep_job(document)
    state = _uep_search(-1.0)

    assert not record_uep_minima(document, job, {}, {"results": []})
    assert record_uep_minima(document, job, {}, state)
    # A turned camera emits the same grouping again.
    assert not record_uep_minima(document, job, state, {**state, "log": "Searched again"})


def test_a_tolerance_that_gives_the_same_groups_records_nothing(document) -> None:
    job = _uep_job(document)
    state = _uep_search(-1.0)
    regrouped = _uep_search(-1.0)
    regrouped["grouping"]["threshold_ang"] = 0.3

    assert record_uep_minima(document, job, {}, state)
    assert not record_uep_minima(document, job, state, regrouped)

    assert len(_actions(document, "uep_minima_found")) == 1


def test_a_tolerance_that_changes_the_groups_is_a_new_finding(document) -> None:
    job = _uep_job(document)
    state = _uep_search(-1.0, -1.5)
    merged = _uep_search(-1.5)
    merged["grouping"]["threshold_ang"] = 0.6

    assert record_uep_minima(document, job, {}, state)
    assert record_uep_minima(document, job, state, merged)

    records = _actions(document, "uep_minima_found")
    assert [len(record.parameters["minima"]) for record in records] == [2, 1]
    assert records[-1].parameters["grouping"]["threshold_ang"] == 0.6


def test_the_results_a_grouping_left_out_are_counted(document) -> None:
    job = _uep_job(document)
    state = _uep_search(-1.0, starts=(0.0, 1.0, 2.0, 3.0))
    state["grouping"]["clusters"][0]["size"] = 3

    assert record_uep_minima(document, job, {}, state)

    assert _actions(document, "uep_minima_found")[0].parameters["excluded_count"] == 1


def test_a_uep_summary_saved_without_a_method_is_not_a_new_grouping_when_restored(document) -> None:
    job = _uep_job(document)
    state = _uep_search(-1.0)
    saved = _uep_search(-1.0)
    del saved["grouping"]["clustering_method"]

    assert not record_uep_minima(document, job, saved, state)


def test_repeating_a_uep_search_from_the_same_starts_records_it_once(document) -> None:
    job = _uep_job(document)

    assert record_uep_minima(document, job, {}, _uep_search(-1.0))
    # The grouping was cleared and made again.
    assert not record_uep_minima(document, job, {}, _uep_search(-1.0))
    # The zero-point energy leaves the classical energies of the groups alone.
    assert not record_uep_minima(document, job, _uep_search(-1.0), _uep_search(-1.0, total=-0.8))
    # New random starts are a new search.
    assert record_uep_minima(document, job, {}, _uep_search(-1.0, starts=(2.0,)))

    assert len(_actions(document, "uep_minima_found")) == 2


# --- magnetic fields -----------------------------------------------------------


def _field_form(tesla: float, *, site_source: str | None = None) -> dict:
    field = {
        "site_label": "Mu 1",
        "muon_position": [0.0, 0.5, 0.0],
        "dipolar_T": [0.0, 0.0, tesla],
        "lorentz_T": [0.0, 0.0, 0.0],
        "contact_T": [0.0, 0.1, 0.0],
        "demag_T": [0.0, 0.0, 0.0],
        "applied_T": [0.0, 0.0, 0.0],
        "total_T": [0.0, 0.1, tesla],
        "magnitude_T": tesla,
    }
    value = {"kind": "commensurate", "results": [field]}
    if site_source:
        value["site_source"] = site_source
    return {
        "magnetic_field_results": value,
        "selected_muon_site": {"label": "4c · cluster 1"},
        "applied_field_T": [0.0, 0.0, 0.0],
    }


def _store(document, form: dict, *, owner: str = MAGNETIC_FIELD_PAGE_OWNER) -> None:
    store_magnetic_field_results(document, owner, form, journal_title="Magnetic Fields")


def test_a_field_calculation_records_its_site_size_and_terms(document) -> None:
    _store(document, _field_form(0.42))

    record = _actions(document, "field_calculated")[0]
    assert record.parameters["site_label"] == "4c · cluster 1"
    assert record.parameters["terms"] == ["dipolar", "contact"]
    assert record.parameters["results"][0]["magnitude_T"] == 0.42
    assert record.parameters["estimate"] is False


def test_a_field_record_keeps_the_settings_the_calculation_used(document) -> None:
    form = _field_form(0.42)
    form["magnetic_field_results"]["results"][0]["calculation_parameters"] = {
        "contact_coupling": 1.2,
        "nnn": 2,
        "rcont": 4.0,
    }
    form["supercell"] = [10, 10, 10]
    form["include_equivalent_sites"] = True

    _store(document, form)

    settings = _actions(document, "field_calculated")[0].parameters["settings"]
    assert settings["contact_coupling_per_A3"] == 1.2
    assert settings["contact_neighbours"] == 2
    assert settings["contact_radius_A"] == 4.0
    assert settings["supercell"] == [10, 10, 10]
    assert settings["equivalent_sites"] is True
    assert settings["distortion_corrected"] is False


def test_each_distinct_field_result_is_recorded_once(document) -> None:
    _store(document, _field_form(0.42))
    _store(document, _field_form(0.42))
    # Choosing another site or setting clears the results; calculating again gives the same values.
    _store(document, {"magnetic_field_results": None})
    _store(document, _field_form(0.42))
    _store(document, _field_form(0.5))

    assert [
        record.parameters["results"][0]["magnitude_T"]
        for record in _actions(document, "field_calculated")
    ] == [0.42, 0.5]


def test_going_back_to_an_earlier_field_adds_a_third_entry(document) -> None:
    for tesla in (0.42, 0.5, 0.42, 0.42):
        _store(document, _field_form(tesla))

    assert [
        record.parameters["results"][0]["magnitude_T"]
        for record in _actions(document, "field_calculated")
    ] == [0.42, 0.5, 0.42]


def test_a_field_source_added_to_a_stored_record_is_not_a_calculation(document) -> None:
    _store(document, _field_form(0.42))
    _store(document, _field_form(0.42, site_source="muon_relaxation"))

    assert len(_actions(document, "field_calculated")) == 1


def test_results_copied_to_a_new_workspace_record_nothing(document) -> None:
    store_magnetic_field_results(document, "workspace", _field_form(0.42))

    assert _actions(document, "field_calculated") == []


def test_a_distribution_record_leaves_out_the_samples(document) -> None:
    form = {
        "magnetic_field_results": {
            "kind": "distribution",
            "results": [
                {
                    "site_label": "Mu 1",
                    "muon_position": [0.0, 0.5, 0.0],
                    "fields_T": [[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
                    "mean_T": [0.0, 0.0, 0.0],
                    "total_rms_T": 0.1,
                    "terms": {"dipolar": {"mean_T": [0.0, 0.0, 0.0], "rms_T": 0.1}},
                    "convergence": [{"converged": False, "message": "Too few samples."}],
                }
            ],
        }
    }

    _store(document, form)

    row = _actions(document, "field_calculated")[0].parameters["results"][0]
    assert "fields_T" not in row
    assert row["total_rms_T"] == 0.1
    assert row["terms"] == {"dipolar": 0.1}
    assert row["not_converged"] == ["Too few samples."]


# --- jobs: quantum corrections and energy barriers -------------------------------


def _controller(document: ProjectDocument, service: ProjectService) -> JobExecutionController:
    return JobExecutionController(
        document_getter=lambda: document,
        project_service=service,
        local_runner=None,
        cluster_runner=None,
        job_output_directory=lambda _job: None,
        job_seed_name=lambda job: job.label,
    )


def _finish(
    document: ProjectDocument, service: ProjectService, job: Job, data: dict, calc_type: str
) -> None:
    """Complete ``job`` with a result, as the shared completion path does."""

    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    run = CalculationRun(job_id=job.id, status=JobStatus.ACTIVE)
    document.runs[run.id] = run
    result = Result(calculation_run_id=run.id, result_type=calc_type, data=data)
    document.results[result.id] = result
    _controller(document, service).complete_job_with_result(
        job, result=result, warnings=[], convergence_achieved=None
    )


def _phonon_rows(document: ProjectDocument) -> dict[str, Job]:
    """One phonon row per eligible relaxed site, by site label."""

    jobs: dict[str, Job] = {}
    mapping: dict[str, str] = {}
    source_runs: dict[str, str] = {}
    for candidate in eligible_quantum_source_candidates(document):
        job = Job(
            label=f"phonon_{candidate.site.label}",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
        )
        document.jobs[job.id] = job
        jobs[candidate.site.label] = job
        mapping[candidate.key] = str(job.id)
        source_runs[candidate.key] = str(candidate.run.id)
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={
            "phonon_job_ids_by_label": mapping,
            "phonon_source_run_ids_by_label": source_runs,
        },
    )
    document.calculations[definition.id] = definition
    return jobs


def _zpe_data(zpe: float, **extra: object) -> dict:
    return {
        "muon_zpe_total_eV": zpe,
        "muon_zpe_modes": [
            {"mode_index": 1, "frequency_cm": 3000.0, "participation": 0.9, "width_A": 0.2}
        ],
        "w1_entanglement_witness": -0.01,
        "w1_definition": "participation_minus_3",
        **extra,
    }


def _finish_phonon(document, service, job: Job, zpe: float, **extra: object) -> None:
    _finish(document, service, job, _zpe_data(zpe, **extra), QUANTUM_PHONON_CALC_TYPE)


def test_a_phonon_result_records_the_site_zpe_and_its_modes(document, service) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    job = _phonon_rows(document)["A"]

    _finish_phonon(document, service, job, 0.68, phonon_warnings=["Check the muon mass."])

    record = _actions(document, "quantum_corrected")[0]
    assert record.job_id == job.id
    assert record.parameters["site_label"] == "A"
    assert record.parameters["charge_state_label"] == "positive muon"
    assert record.parameters["muon_zpe_total_eV"] == 0.68
    assert record.parameters["mode_frequencies_cm"] == [3000.0]
    assert record.parameters["warnings"] == ["Check the muon mass."]
    # One site has nothing to be ordered against.
    assert record.parameters["comparison"] == []
    assert record.parameters["ordering_changed"] is None


@pytest.mark.parametrize(
    ("zpe_a", "zpe_b", "changed", "lowest"),
    [(0.6, 0.6, False, "A"), (0.9, 0.5, True, "B")],
    ids=["unchanged", "swapped"],
)
def test_a_phonon_result_says_whether_the_zpe_reorders_the_sites(
    document, service, zpe_a: float, zpe_b: float, changed: bool, lowest: str
) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    add_relaxed_muon_site(document, label="B", total_energy=-99.9)
    jobs = _phonon_rows(document)

    _finish_phonon(document, service, jobs["A"], zpe_a)
    _finish_phonon(document, service, jobs["B"], zpe_b)

    first, second = _actions(document, "quantum_corrected")
    assert first.parameters["ordering_changed"] is None
    assert second.parameters["ordering_changed"] is changed
    comparison = second.parameters["comparison"]
    assert comparison[0]["site_label"] == lowest
    assert comparison[0]["corrected_energy_eV"] == 0.0
    by_label = {row["site_label"]: row for row in comparison}
    assert by_label["A"]["relative_energy_eV"] == pytest.approx(0.0)
    assert by_label["B"]["relative_energy_eV"] == pytest.approx(0.1)


def test_sites_in_another_charge_state_are_not_compared(document, service) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    add_relaxed_muon_site(
        document,
        label="B",
        total_energy=-101.0,
        charge_calc_type=MUON_RELAXATION_CALC_TYPES[MUONIUM_CHARGE_STATE],
    )
    jobs = _phonon_rows(document)

    _finish_phonon(document, service, jobs["A"], 0.6)
    _finish_phonon(document, service, jobs["B"], 0.5)

    assert [
        record.parameters["ordering_changed"] for record in _actions(document, "quantum_corrected")
    ] == [None, None]


def test_running_a_phonon_job_again_with_the_same_inputs_records_it_once(document, service) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    job = _phonon_rows(document)["A"]

    _finish_phonon(document, service, job, 0.68)
    _finish_phonon(document, service, job, 0.68)

    assert len(_actions(document, "quantum_corrected")) == 1


def test_a_phonon_job_run_with_changed_settings_is_a_new_finding(document, service) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    job = _phonon_rows(document)["A"]
    _finish_phonon(document, service, job, 0.68)

    definition = next(iter(document.calculations.values()))
    key = next(iter(definition.parameters["phonon_job_ids_by_label"]))
    definition.parameters["configuration"] = {
        "row_settings": {key: {"parameter_values": {"cut_off_energy": 900.0}}}
    }
    _finish_phonon(document, service, job, 0.7)

    assert len(_actions(document, "quantum_corrected")) == 2


def test_a_phonon_result_without_a_zpe_records_nothing(document, service) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    job = _phonon_rows(document)["A"]

    _finish(document, service, job, {}, QUANTUM_PHONON_CALC_TYPE)

    assert _actions(document, "quantum_corrected") == []


def _hyperfine_rows(document: ProjectDocument) -> dict[str, Job]:
    """One magres row per eligible relaxed source, by source key."""

    jobs: dict[str, Job] = {}
    for candidate in eligible_quantum_source_candidates(document):
        job = Job(
            label=f"hyperfine_{candidate.site.label}",
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type=HYPERFINE_CALC_TYPE,
        )
        document.jobs[job.id] = job
        jobs[candidate.key] = job
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_SET_CALC_TYPE,
        parameters={"job_ids_by_label": {key: str(job.id) for key, job in jobs.items()}},
    )
    document.calculations[definition.id] = definition
    return jobs


def _coupling(isotropic: float = 512.344, **extra: object) -> dict:
    return {
        "isotropic_mhz": isotropic,
        "contact_field_T": 0.47123,
        "dipolar_principal_mhz": [-1.234, 0.5, 0.734],
        "charge_state": "positive_muon",
        **extra,
    }


def _finish_hyperfine(document, service, job: Job, data: dict) -> None:
    _finish(document, service, job, data, HYPERFINE_CALC_TYPE)


def test_a_hyperfine_result_records_its_site_and_coupling(document, service) -> None:
    add_relaxed_muon_site(document, label="A")
    (job,) = _hyperfine_rows(document).values()

    _finish_hyperfine(document, service, job, _coupling())

    (record,) = [
        record
        for record in service.load_project(document.project_root).provenance
        if record.action == "hyperfine_calculated"
    ]
    assert record.job_id == job.id
    assert record.workflow_stage == WorkflowStage.HYPERFINE_COUPLING
    assert record.parameters["site_label"] == "A"
    assert record.parameters["charge_state_label"] == "positive muon"
    assert record.parameters["isotropic_mhz"] == 512.344
    assert record.parameters["contact_field_T"] == 0.47123
    assert record.parameters["dipolar_principal_mhz"] == [-1.234, 0.5, 0.734]


def test_running_a_hyperfine_job_again_with_the_same_inputs_records_it_once(
    document, service
) -> None:
    add_relaxed_muon_site(document, label="A")
    (job,) = _hyperfine_rows(document).values()

    _finish_hyperfine(document, service, job, _coupling())
    _finish_hyperfine(document, service, job, _coupling())

    assert len(_actions(document, "hyperfine_calculated")) == 1


def test_a_hyperfine_job_run_with_changed_settings_is_a_new_finding(document, service) -> None:
    add_relaxed_muon_site(document, label="A")
    ((key, job),) = _hyperfine_rows(document).items()
    _finish_hyperfine(document, service, job, _coupling())

    definition = next(iter(document.calculations.values()))
    definition.parameters["configuration"] = {
        "row_settings": {key: {"parameter_values": {"cut_off_energy": 900.0}}}
    }
    _finish_hyperfine(document, service, job, _coupling(500.0))

    assert len(_actions(document, "hyperfine_calculated")) == 2


def test_a_hyperfine_rerun_after_the_source_moved_on_mid_run_is_a_new_finding(
    document, service
) -> None:
    add_relaxed_muon_site(document, label="A")
    (job,) = _hyperfine_rows(document).values()
    # The source relaxation finished again while this job ran on its old geometry.
    _finish_hyperfine(document, service, job, _coupling(512.344))

    _finish_hyperfine(document, service, job, _coupling(498.1))

    assert [
        record.parameters["isotropic_mhz"] for record in _actions(document, "hyperfine_calculated")
    ] == [512.344, 498.1]


def test_a_hyperfine_result_without_a_coupling_records_nothing(document, service) -> None:
    add_relaxed_muon_site(document, label="A")
    (job,) = _hyperfine_rows(document).values()

    _finish_hyperfine(document, service, job, {"charge_state": "positive_muon"})

    assert _actions(document, "hyperfine_calculated") == []


def test_a_hyperfine_result_names_a_second_charge_state_as_its_row(document, service) -> None:
    host = host_structure()
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    site = add_relaxed_muon_site(document, label="Manual Site 1")
    _job, muonium_key = add_second_charge_state_relaxation(
        document, site, charge_state=MUONIUM_CHARGE_STATE
    )
    jobs = _hyperfine_rows(document)

    _finish_hyperfine(document, service, jobs[str(site.id)], _coupling())
    _finish_hyperfine(
        document, service, jobs[muonium_key], _coupling(800.0, charge_state="muonium")
    )

    first, second = _actions(document, "hyperfine_calculated")
    assert first.parameters["site_label"] == "Manual Site 1"
    assert second.parameters["site_label"] == "Manual Site 1 (muonium)"
    assert second.parameters["charge_state_label"] == "muonium"


def _neb_job(document: ProjectDocument, charge_state: str = "muon_plus") -> Job:
    """A NEB job bound to a generated path between two relaxed sites."""

    reactant = add_relaxed_muon_site(document, label="4c")
    product = add_relaxed_muon_site(document, label="T_A")
    job = Job(
        label="barrier_neb",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    document.jobs[job.id] = job
    key = f"{reactant.id}:{product.id}:1"
    document.ui_state["energy_barriers_form"] = {
        "generated_sources": [
            {
                "key": key,
                "reactant_site_id": str(reactant.id),
                "product_site_id": str(product.id),
                "path_length_ang": 2.5,
                "charge_state": charge_state,
            }
        ]
    }
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={"job_ids_by_label": {key: str(job.id)}},
    )
    document.calculations[definition.id] = definition
    return job


def _neb_data() -> dict:
    return {"barrier_height_eV": 0.31, "num_images": 3, "image_energies_eV": [-5.0, -4.69, -4.9]}


def test_a_neb_result_records_the_path_and_its_barriers_once(document, service) -> None:
    job = _neb_job(document)

    _finish(document, service, job, _neb_data(), NUDGED_ELASTIC_BAND_CALC_TYPE)
    _finish(document, service, job, _neb_data(), NUDGED_ELASTIC_BAND_CALC_TYPE)

    records = _actions(document, "barrier_calculated")
    assert len(records) == 1
    parameters = records[0].parameters
    assert (parameters["start_label"], parameters["end_label"]) == ("4c", "T_A")
    assert parameters["charge_state_label"] is not None
    assert parameters["forward_barrier_eV"] == pytest.approx(0.31)
    assert parameters["reverse_barrier_eV"] == pytest.approx(0.21)
    assert parameters["endpoint_delta_eV"] == pytest.approx(0.1)
    assert parameters["num_images"] == 3
    assert parameters["path_length_ang"] == 2.5


def test_a_neb_result_with_no_energies_records_nothing(document, service) -> None:
    job = _neb_job(document)

    _finish(document, service, job, {"num_images": 0}, NUDGED_ELASTIC_BAND_CALC_TYPE)

    assert _actions(document, "barrier_calculated") == []


def _pristine_job(
    document: ProjectDocument, service: ProjectService, *, fix_all_cell: bool = False
) -> tuple[Job, Structure]:
    """A Pristine Relaxation row ``relax_1`` on the CoF₂ host, with its job."""

    host = cof2_host(a=4.695, c=3.18)
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    job = Job(
        label="pristine_relax_relax_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type=PRISTINE_RELAXATION_CALC_TYPE,
    )
    document.jobs[job.id] = job
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type=PRISTINE_RELAXATION_CALC_TYPE,
        input_structure_ids=[host.id],
        parameters={
            "job_ids_by_label": {"relax_1": str(job.id)},
            "configuration": {
                "rows": [{"label": "relax_1", "fix_all_cell": fix_all_cell, "parameter_values": {}}]
            },
        },
    )
    document.calculations[definition.id] = definition
    return job, host


def _finish_pristine(
    document: ProjectDocument, service: ProjectService, job: Job, relaxed: Structure | None
) -> None:
    """Complete ``job`` as the Pristine Relaxation controller stores its result."""

    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    structure = relaxed if relaxed is not None else cof2_host()
    _run, result = attach_pristine_relaxation_result(
        document, structure, job=job, status=JobStatus.ACTIVE, convergence_achieved=None
    )
    if relaxed is None:
        result.derived_structure_ids = []
    else:
        document.structures[relaxed.id] = relaxed
    _controller(document, service).complete_job_with_result(
        job, result=result, warnings=[], convergence_achieved=None
    )


def test_a_pristine_relaxation_records_what_it_did_to_the_cell(document, service) -> None:
    job, host = _pristine_job(document, service)

    _finish_pristine(
        document, service, job, cof2_host(a=4.709, c=3.1736, u=0.3035, parent_structure_id=host.id)
    )

    (record,) = [
        record
        for record in service.load_project(document.project_root).provenance
        if record.action == "pristine_relaxed"
    ]
    assert record.job_id == job.id
    assert record.workflow_stage == WorkflowStage.PRISTINE_RELAXATION
    assert record.parameters["row_label"] == "relax_1"
    assert record.parameters["fixed_cell"] is False
    assert record.parameters["lattice_before"]["a"] == pytest.approx(4.695)
    assert record.parameters["lattice_after"]["c"] == pytest.approx(3.1736)
    assert record.parameters["rmsd_A"] > 0
    assert record.parameters["space_group_before"] == "P4₂/mnm (136)"
    assert record.parameters["same_space_group"] is True


def test_a_pristine_relaxation_entry_reads_the_numbers_of_its_comparison_table(
    document, service
) -> None:
    job, host = _pristine_job(document, service)
    relaxed = cof2_host(a=4.709, c=3.1736, u=0.3035, parent_structure_id=host.id)
    _finish_pristine(document, service, job, relaxed)

    table = build_comparison_table(
        label="Comparison 1",
        host=pristine_host_structure(document),
        inputs=comparison_inputs(document, [_completed_pristine(job, relaxed)]),
        jobs=[_completed_pristine(job, relaxed)],
    )
    (entry,) = [
        entry
        for day in build_journal("Study", document.provenance).days
        for entry in day.entries
        if entry.title == "Pristine relaxation finished"
    ]

    experimental = table.result_data["experimental_values"]
    (column,) = table.result_data["dft_columns"]
    shown = {definition.key: definition for definition in metric_definitions()}
    lines = entry_details(entry).lines
    for key in ("a", "b", "c", "alpha", "beta", "gamma", "cell_volume"):
        label = f"{shown[key].label} ({shown[key].unit})"
        expected = f"{label}: {experimental[key]['display']} → {column['values'][key]['display']}"
        # A line whose value reads the same before and after is left out.
        unchanged = column["values"][key]["display"].startswith(f"{experimental[key]['display']} (")
        assert (expected in lines) is not unchanged, key
    for key in ("rmsd", "max_displacement"):
        # The card gives three significant figures where the table gives six.
        label = f"{shown[key].label} ({shown[key].unit})"
        assert f"{label}: {column['values'][key]['value']:#.3g}" in lines
    assert column["values"]["a"]["display"].endswith("(+0.30 %)")
    assert column["values"]["c"]["display"].endswith("(-0.20 %)")
    assert column["values"]["space_group_match"]["display"] == "Yes"
    assert entry.body == "Relaxed cell: a +0.30 %, b +0.30 %, c -0.20 %; space group unchanged"


def _completed_pristine(job: Job, relaxed: Structure) -> CompletedPristineJob:
    return CompletedPristineJob(
        job_id=job.id,
        job_label="relax_1",
        structure_id=relaxed.id,
        supercell_label="Unit cell",
        status="completed",
        total_energy=None,
        lattice_a=None,
        lattice_b=None,
        lattice_c=None,
        parameter_values={},
    )


def test_a_pristine_relaxation_that_lowered_the_symmetry_names_both_groups(
    document, service
) -> None:
    job, host = _pristine_job(document, service)

    _finish_pristine(
        document, service, job, cof2_host(a=4.709, c=3.18, b=4.68, parent_structure_id=host.id)
    )

    (record,) = _actions(document, "pristine_relaxed")
    assert record.parameters["same_space_group"] is False
    assert record.parameters["space_group_after"] == "Pnnm (58)"
    (entry,) = build_journal("Study", [record]).days[0].entries
    assert entry.body == (
        "Relaxed cell: a +0.30 %, b -0.32 %; space group P4₂/mnm (136) → Pnnm (58)"
    )


def test_a_fixed_cell_pristine_relaxation_says_cell_fixed(document, service) -> None:
    job, host = _pristine_job(document, service, fix_all_cell=True)

    _finish_pristine(
        document, service, job, cof2_host(a=4.695, c=3.18, u=0.3035, parent_structure_id=host.id)
    )

    (record,) = _actions(document, "pristine_relaxed")
    assert record.parameters["fixed_cell"] is True
    (entry,) = build_journal("Study", [record]).days[0].entries
    assert entry.body == "Relaxed cell: cell fixed; space group unchanged"


def test_a_pristine_relaxation_without_a_relaxed_structure_records_nothing(
    document, service
) -> None:
    job, _host = _pristine_job(document, service)

    _finish_pristine(document, service, job, None)

    assert _actions(document, "pristine_relaxed") == []


def test_running_a_pristine_relaxation_again_with_the_same_result_records_it_once(
    document, service
) -> None:
    job, host = _pristine_job(document, service)
    relaxed = cof2_host(a=4.709, c=3.1736, parent_structure_id=host.id)

    _finish_pristine(document, service, job, relaxed)
    _finish_pristine(document, service, job, relaxed)
    # A continuation that moves the cell again is a new finding.
    _finish_pristine(
        document, service, job, cof2_host(a=4.712, c=3.1736, parent_structure_id=host.id)
    )

    assert [
        round(record.parameters["lattice_after"]["a"], 3)
        for record in _actions(document, "pristine_relaxed")
    ] == [4.709, 4.712]


def test_a_pristine_relaxation_finds_its_row_by_job_when_another_host_has_the_label(
    document, service
) -> None:
    job, host = _pristine_job(document, service, fix_all_cell=True)
    # A later definition on another host has a row of the same label bound to another job.
    other_host = cof2_host(a=4.8, c=3.2, label="Other")
    service.add_structure(document, other_host)
    later = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type=PRISTINE_RELAXATION_CALC_TYPE,
        input_structure_ids=[other_host.id],
        parameters={
            "job_ids_by_label": {"relax_1": str(uuid4())},
            "configuration": {"rows": [{"label": "relax_1", "fix_all_cell": False}]},
        },
    )
    document.calculations[later.id] = later

    _finish_pristine(document, service, job, cof2_host(parent_structure_id=host.id))

    (record,) = _actions(document, "pristine_relaxed")
    assert record.parameters["row_label"] == "relax_1"
    assert record.parameters["fixed_cell"] is True


def test_a_pristine_relaxation_starts_from_its_row_input_and_needs_one(document, service) -> None:
    job, host = _pristine_job(document, service)
    # Without a recorded parent, the row's input structure is the start.
    _finish_pristine(document, service, job, cof2_host(a=4.709, c=3.1736))
    (record,) = _actions(document, "pristine_relaxed")
    assert record.parameters["lattice_before"]["a"] == pytest.approx(4.695)

    # Another host becoming active is never taken for a start that is gone.
    other_host = cof2_host(a=4.8, c=3.2, label="Other")
    service.add_structure(document, other_host)
    document.project.host_structure_id = other_host.id
    del document.structures[host.id]
    _finish_pristine(document, service, job, cof2_host(a=4.712, c=3.1736))

    assert len(_actions(document, "pristine_relaxed")) == 1


def test_other_results_record_no_finding(document, service) -> None:
    job = Job(label="relax", calc_type="castep_geometry_optimization")
    document.jobs[job.id] = job

    _finish(document, service, job, {"total_energy": -1.0}, job.calc_type)

    assert _actions(document, "quantum_corrected") == []
    assert _actions(document, "barrier_calculated") == []
    assert _actions(document, "hyperfine_calculated") == []
    assert _actions(document, "pristine_relaxed") == []


def test_a_finding_that_cannot_be_written_keeps_the_result(document, monkeypatch) -> None:
    def refuse(_store, _payload) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ProjectStore, "append_provenance", refuse)

    assert record_finding(document, _finding("same")) is False
    assert _actions(document, "a_finding") == []

    # Nothing was written, so the same finding can still be recorded once the disk recovers.
    monkeypatch.undo()
    assert record_finding(document, _finding("same")) is True


def test_a_failing_finding_does_not_undo_the_job_completion(document, service, monkeypatch) -> None:
    import mufinder.services.job_execution_controller as controller_module

    def explode(*_args: object) -> bool:
        raise RuntimeError("boom")

    monkeypatch.setattr(controller_module, "record_job_finding", explode)
    job = Job(label="relax", calc_type="castep_geometry_optimization")
    document.jobs[job.id] = job

    _finish(document, service, job, {}, job.calc_type)

    assert job.status == JobStatus.COMPLETED


def test_a_row_run_in_a_newer_definition_replaces_its_older_zpe(document, service) -> None:
    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    add_relaxed_muon_site(document, label="B", total_energy=-99.9)
    jobs = _phonon_rows(document)
    _finish_phonon(document, service, jobs["B"], 0.1)
    # Row B is bound to a new job, which has no result yet.
    definition = next(iter(document.calculations.values()))
    newer = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        created_at=definition.created_at + timedelta(seconds=1),
        parameters={
            "phonon_job_ids_by_label": {
                key: (str(uuid4()) if job_id == str(jobs["B"].id) else job_id)
                for key, job_id in definition.parameters["phonon_job_ids_by_label"].items()
            },
            "phonon_source_run_ids_by_label": definition.parameters[
                "phonon_source_run_ids_by_label"
            ],
        },
    )
    document.calculations[newer.id] = newer

    _finish_phonon(document, service, jobs["A"], 0.6)

    record = _actions(document, "quantum_corrected")[-1]
    assert record.parameters["comparison"] == []
    assert record.parameters["ordering_changed"] is None


def _move_on_relaxation(document: ProjectDocument, label: str) -> None:
    """Record that site ``label``'s phonon inputs were written from an earlier relaxation run."""

    definition = max(document.calculations.values(), key=lambda item: item.created_at)
    site = next(site for site in document.sites.values() if site.label == label)
    definition.parameters["phonon_source_run_ids_by_label"][str(site.id)] = str(uuid4())


def _sites_a_and_b(document: ProjectDocument) -> dict[str, Job]:
    """Sites A and B at dE 0 and +0.257, the numbers the Quantum Corrections tests hand-check."""

    add_relaxed_muon_site(document, label="A", total_energy=-100.0)
    add_relaxed_muon_site(document, label="B", total_energy=-99.743)
    return _phonon_rows(document)


def test_a_zpe_from_an_earlier_relaxation_stays_out_of_the_comparison(document, service) -> None:
    """Hand-checked: without A, B alone has no comparable partner, so neither is compared."""

    jobs = _sites_a_and_b(document)
    _move_on_relaxation(document, "A")

    _finish_phonon(document, service, jobs["A"], 0.558)
    _finish_phonon(document, service, jobs["B"], 0.654)

    first, second = _actions(document, "quantum_corrected")
    assert first.parameters["zpe_mark"] == "earlier"
    assert "earlier geometry" in first.parameters["ranking_notes"][0]
    assert first.parameters["comparison"] == []
    assert first.parameters["ordering_changed"] is None
    assert second.parameters["comparison"] == []
    assert second.parameters["not_ranked"] == ["A (earlier)"]
    assert second.parameters["ordering_changed"] is None


def test_a_site_outside_the_ranking_says_nothing_about_the_order_of_the_others(
    document, service
) -> None:
    add_relaxed_muon_site(document, label="C", total_energy=-99.5)
    jobs = _sites_a_and_b(document)
    _finish_phonon(document, service, jobs["A"], 0.558)
    _finish_phonon(document, service, jobs["B"], 0.654)
    _move_on_relaxation(document, "C")

    _finish_phonon(document, service, jobs["C"], 0.7)

    record = _actions(document, "quantum_corrected")[-1]
    assert [row["site_label"] for row in record.parameters["comparison"]] == ["A", "B"]
    assert record.parameters["ordering_changed"] is None


def test_a_zpe_with_no_record_of_its_relaxation_stays_out_of_the_comparison(
    document, service
) -> None:
    jobs = _sites_a_and_b(document)
    next(iter(document.calculations.values())).parameters["phonon_source_run_ids_by_label"] = {}

    _finish_phonon(document, service, jobs["A"], 0.558)

    record = _actions(document, "quantum_corrected")[-1]
    assert record.parameters["zpe_mark"] == "unconfirmed"
    assert record.parameters["comparison"] == []


def test_a_saddle_cannot_set_the_zero_of_the_comparison(document, service) -> None:
    """Hand-checked: A's sum -99.442 is the zero, so saddle B at -99.743 + 0.100 reads -0.201.

    The saddle's total leaves a mode out, so before this rule B was the zero and A read +0.201.
    """

    jobs = _sites_a_and_b(document)
    _finish_phonon(document, service, jobs["A"], 0.558)
    _finish(
        document,
        service,
        jobs["B"],
        {
            "muon_zpe_total_eV": 0.1,
            "muon_zpe_modes": [{"frequency_cm": -300.0}],
            "phonon_warnings": ["Selected muon-dominated modes include non-positive frequencies."],
        },
        QUANTUM_PHONON_CALC_TYPE,
    )

    record = _actions(document, "quantum_corrected")[-1]
    by_label = {row["site_label"]: row for row in record.parameters["comparison"]}
    assert by_label["A"]["corrected_energy_eV"] == 0.0
    assert by_label["A"]["warned"] is False
    assert by_label["B"]["corrected_energy_eV"] == pytest.approx(-0.201)
    assert by_label["B"]["warned"] is True
    assert by_label["B"]["relative_energy_eV"] == pytest.approx(0.257)
    assert record.parameters["ordering_changed"] is True


def test_a_comparison_of_only_saddles_takes_its_zero_from_them_and_says_so(
    document, service
) -> None:
    jobs = _sites_a_and_b(document)
    for label, zpe in (("A", 0.558), ("B", 0.654)):
        _finish(
            document,
            service,
            jobs[label],
            {"muon_zpe_total_eV": zpe, "muon_zpe_modes": [{"frequency_cm": -300.0}]},
            QUANTUM_PHONON_CALC_TYPE,
        )

    record = _actions(document, "quantum_corrected")[-1]
    assert [row["corrected_energy_eV"] for row in record.parameters["comparison"]] == [
        0.0,
        pytest.approx(0.353),
    ]
    assert "zero is the lowest of them" in record.parameters["ranking_notes"][0]


def test_a_finding_already_written_keeps_the_numbers_it_was_written_with(document, service) -> None:
    jobs = _sites_a_and_b(document)
    _finish_phonon(document, service, jobs["A"], 0.558)
    _finish_phonon(document, service, jobs["B"], 0.654)
    written = _actions(document, "quantum_corrected")[-1]
    numbers = [row["corrected_energy_eV"] for row in written.parameters["comparison"]]

    _move_on_relaxation(document, "A")
    document_records = _actions(document, "quantum_corrected")

    assert document_records[-1] is written
    assert [row["corrected_energy_eV"] for row in written.parameters["comparison"]] == numbers
    assert numbers == [0.0, pytest.approx(0.353)]


def test_a_rerun_that_brings_the_zpe_into_the_ranking_is_a_new_finding_the_same_day(
    document, service
) -> None:
    jobs = _sites_a_and_b(document)
    definition = next(iter(document.calculations.values()))
    site = next(site for site in document.sites.values() if site.label == "A")
    current_run = definition.parameters["phonon_source_run_ids_by_label"][str(site.id)]
    _finish_phonon(document, service, jobs["B"], 0.654)
    _move_on_relaxation(document, "A")
    _finish_phonon(document, service, jobs["A"], 0.558)

    definition.parameters["phonon_source_run_ids_by_label"][str(site.id)] = current_run
    _finish_phonon(document, service, jobs["A"], 0.558)

    _b_record, first, second = _actions(document, "quantum_corrected")
    assert first.parameters["zpe_mark"] == "earlier"
    assert first.parameters["comparison"] == []
    assert second.parameters["zpe_mark"] == ""
    assert [row["site_label"] for row in second.parameters["comparison"]] == ["A", "B"]


# --- site names: the Muon Sites name the pages show -------------------------------


def _pin_sites(document: ProjectDocument, service: ProjectService, *pins: tuple[str, str]) -> dict:
    """Pin the relaxed sites labelled in ``pins`` as clusters 1, 2, ... with those Wyckoff labels.

    Returns the pinned workspace.
    """

    host = host_structure()
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    by_label = {site.label: site for site in document.sites.values()}
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(index, relaxation_job_id(document, by_label[label]), wyckoff_label=wyckoff)
            for index, (label, wyckoff) in enumerate(pins, start=1)
        ],
    )
    pin_workspace(document, workspace)
    return workspace


def test_a_zpe_names_a_pinned_site_by_its_muon_sites_name(document, service) -> None:
    add_relaxed_muon_site(document, label="Manual Site 1", total_energy=-100.0)
    add_relaxed_muon_site(document, label="Manual Site 2", total_energy=-99.9)
    jobs = _phonon_rows(document)
    _pin_sites(document, service, ("Manual Site 1", "24d"))

    _finish_phonon(document, service, jobs["Manual Site 1"], 0.6)
    _finish_phonon(document, service, jobs["Manual Site 2"], 0.6)

    first, second = _actions(document, "quantum_corrected")
    assert first.parameters["site_label"] == "24d · site 1"
    # A site that was never grouped is named as the Quantum Corrections page names it.
    assert second.parameters["site_label"] == "Manual Site 2"
    assert {row["site_label"] for row in second.parameters["comparison"]} == {
        "24d · site 1",
        "Manual Site 2",
    }


def test_a_hyperfine_result_names_a_pinned_site_by_its_catalogue_name(document, service) -> None:
    add_relaxed_muon_site(document, label="Manual Site 1")
    (job,) = _hyperfine_rows(document).values()
    _pin_sites(document, service, ("Manual Site 1", "24d"))

    _finish_hyperfine(document, service, job, _coupling())

    (record,) = _actions(document, "hyperfine_calculated")
    assert record.parameters["site_label"] == "24d · site 1"


def test_a_hyperfine_result_whose_source_restarted_keeps_its_charge_state(
    document, service
) -> None:
    host = host_structure()
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    site = add_relaxed_muon_site(document, label="Manual Site 1")
    muonium_job, muonium_key = add_second_charge_state_relaxation(
        document, site, charge_state=MUONIUM_CHARGE_STATE
    )
    jobs = _hyperfine_rows(document)
    muonium_job.status = JobStatus.ACTIVE
    data = _coupling()
    del data["charge_state"]

    _finish_hyperfine(document, service, jobs[muonium_key], data)

    (record,) = _actions(document, "hyperfine_calculated")
    assert record.parameters["charge_state_label"] == "muonium"


def test_a_hyperfine_result_whose_source_restarted_keeps_its_catalogue_name(
    document, service
) -> None:
    site = add_relaxed_muon_site(document, label="Manual Site 1")
    (job,) = _hyperfine_rows(document).values()
    _pin_sites(document, service, ("Manual Site 1", "24d"))
    relaxation = document.jobs[relaxation_job_id(document, site)]
    relaxation.status = JobStatus.ACTIVE

    _finish_hyperfine(
        document,
        service,
        job,
        _coupling(source_site_id=str(site.id), source_relaxation_job_id=str(relaxation.id)),
    )

    (record,) = _actions(document, "hyperfine_calculated")
    assert record.parameters["site_label"] == "24d · site 1"


def test_a_barrier_names_its_pinned_ends_as_energy_barriers_names_a_hop(document, service) -> None:
    job = _neb_job(document)
    by_label = {site.label: site for site in document.sites.values()}
    # A path generated on the page records the relaxation behind each end.
    document.ui_state["energy_barriers_form"]["generated_sources"][0].update(
        reactant_job_id=str(relaxation_job_id(document, by_label["4c"])),
        product_job_id=str(relaxation_job_id(document, by_label["T_A"])),
    )
    _pin_sites(document, service, ("4c", "8g"))

    _finish(document, service, job, _neb_data(), NUDGED_ELASTIC_BAND_CALC_TYPE)

    parameters = _actions(document, "barrier_calculated")[0].parameters
    # Energy Barriers names a pinned end ``8g · site 1``; an end never grouped keeps
    # its own label.
    assert (parameters["start_label"], parameters["end_label"]) == ("8g · site 1", "T_A")


def _relaxation_cluster_site(workspace: dict, index: int = 0) -> dict:
    """A relaxation cluster saved as the Magnetic Fields page's selected site."""

    cluster = workspace["clustering"]["result"]["clusters"][index]
    return {
        "source": "relaxation_clustering",
        "label": f"{workspace['name']} cluster {cluster['cluster_index']}",
        "cluster_label": f"Cluster {cluster['cluster_index']}",
        "properties": {"workspace": workspace, "cluster": cluster},
    }


def test_a_field_at_a_pinned_cluster_names_it_by_its_muon_sites_name(document, service) -> None:
    add_relaxed_muon_site(document, label="Manual Site 1")
    workspace = _pin_sites(document, service, ("Manual Site 1", "24d"))
    form = _field_form(0.42)
    form["selected_muon_site"] = _relaxation_cluster_site(workspace)

    _store(document, form)

    assert _actions(document, "field_calculated")[0].parameters["site_label"] == "24d · cluster 1"


def test_a_field_at_a_cluster_that_is_not_pinned_keeps_the_pages_label(document) -> None:
    site = add_relaxed_muon_site(document, label="Manual Site 1")
    workspace = clustered_workspace(
        host_structure(), [ClusterSpec(1, relaxation_job_id(document, site))]
    )
    form = _field_form(0.42)
    form["selected_muon_site"] = _relaxation_cluster_site(workspace)

    _store(document, form)

    parameters = _actions(document, "field_calculated")[0].parameters
    assert parameters["site_label"] == "Analysis cluster 1"
