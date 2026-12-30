"""Source-candidate queries over a project document."""

from __future__ import annotations

import os
import re
import time

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest

from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    muon_charge_state_prefix,
    muon_relaxation_calc_type,
)
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    MuonSite,
    Result,
    StoppingSite,
    Structure,
)
from mufinder.persistence import project_codec
from mufinder.persistence.codec import to_jsonable
from mufinder.services.job_paths import folder_seed_owners, normalized_dir_key
from mufinder.services.muon_sites_summary import pinned_source_selection
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.services.project_summary import latest_run_for_job
from mufinder.services.source_candidates import (
    RESULT_ROW_PREFIX,
    remove_selected_sources,
    CompletedPristineJob,
    CompletedRelaxationAnalysisSource,
    charge_state_for_job,
    job_charge_states,
    charge_state_label_for_job,
    coerce_fractional_triplet,
    completed_energy_barrier_neb_candidates,
    completed_muon_relaxation_sources,
    completed_pristine_relaxation_jobs,
    default_displacement_reference_id,
    eligible_energy_barrier_source_candidates,
    eligible_quantum_source_candidates,
    energy_barrier_form_state,
    energy_barrier_generated_sources,
    energy_barrier_max_path_length_text,
    energy_barrier_neb_result_path_label,
    energy_barrier_neb_source_candidates,
    energy_barrier_neb_sources_by_job_id,
    energy_barrier_path_preview_structure,
    energy_barrier_hop_copies,
    energy_barrier_hop_symmetry,
    energy_barrier_source_label,
    enumerate_energy_barrier_source_candidates,
    float_from_source,
    fractional_triplet_from_source,
    hop_charge_state_problem,
    keep_stored_path_keys,
    mixes_calculations,
    newest_completed_structure_id,
    newest_results_for_calc_type,
    orphan_result_charge_label,
    orphan_result_site_label,
    pristine_displacement_reference_options,
    quantum_seed_name_for_key,
    quantum_source_candidate_by_key,
    quantum_source_key,
    quantum_source_label,
    quantum_source_labels_by_key,
    PhononZpeSource,
    phonon_zpe_source_state,
    quantum_source_corrected_relative_energies,
    quantum_source_relative_energies,
    relaxation_sources_for_labels,
    result_row_key,
    run_for_result,
    selected_energy_barrier_endpoint_keys,
    serialize_energy_barrier_neb_sources,
    serialize_energy_barrier_source_candidates,
    serialize_quantum_sources,
    site_charge_state_relaxation_jobs,
    source_relaxation_parameter_values,
    uuid_from_source,
)
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
)
from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE
from tests.support.jobs import set_job_state, state_fields
from tests.support.muon_sites import (
    ClusterSpec,
    MUONIUM_RELAXATION_CALC_TYPE,
    add_relaxed_muon_site,
    bind_muon_relaxation_row,
    clustered_workspace,
    pin_workspace,
    relaxation_job_id,
)
from tests.support.structures import host_structure


#: Words a barrier note must not use: a Hessian count is not a saddle's order.
_SADDLE_ORDER_CLAIM = re.compile(r"first[- ]order|stationary", re.IGNORECASE)


@pytest.fixture
def document(tmp_path: Path) -> ProjectDocument:
    doc = ProjectService().create_project(tmp_path / "sources.mufinder", "Sources")
    host = host_structure(label="host")
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id
    return doc


def _host(doc: ProjectDocument) -> Structure:
    return doc.structures[doc.project.host_structure_id]


def _add_relaxed_source(
    doc: ProjectDocument,
    label: str,
    *,
    energy: float | None,
    muon: tuple[float, float, float] = (0.25, 0.25, 0.25),
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    extra_species: tuple[str, ...] = (),
    job_label: str | None = None,
) -> MuonSite:
    host = _host(doc)
    species = ["Si", "Si", *extra_species, "H:mu"]
    positions = (
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]] + [[0.1, 0.1, 0.1]] * len(extra_species) + [list(muon)]
    )
    relaxed = Structure(
        label=f"{label} relaxed",
        origin="muon_relaxation",
        lattice_vectors=[list(vector) for vector in host.lattice_vectors],
        species=species,
        fractional_positions=positions,
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed.id] = relaxed
    job = Job(
        label=job_label if job_label is not None else f"mu-{label}",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type(charge_state),
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job.id] = job
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result = Result(calculation_run_id=run.id, derived_structure_ids=[relaxed.id])
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(label=label, status="relaxed", relaxation_run_id=run.id, total_energy_eV=energy)
    doc.sites[site.id] = site
    return site


_T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _state_of(
    document, site, *, recorded=None, created=_T0, submitted=None, relaxed=None, job_relaxed=None
):
    candidate = next(
        item for item in eligible_quantum_source_candidates(document) if item.key == str(site.id)
    )
    candidate.run.completed_at = relaxed
    candidate.job.completed_at = job_relaxed
    phonon = Job(label="phonon", created_at=created, submitted_at=submitted)
    return phonon_zpe_source_state(candidate, phonon, recorded), candidate


def _relaxation_job_with_inputs(
    tmp_path: Path, *, param: str | None, cell: str | None = None, **job_fields
) -> Job:
    job = Job(label="relax_site_1", **job_fields)
    output_dir = tmp_path / job.label
    output_dir.mkdir()
    if param is not None:
        (output_dir / f"{job.label}.param").write_text(param, encoding="utf-8")
    if cell is not None:
        (output_dir / f"{job.label}.cell").write_text(cell, encoding="utf-8")
    return job


_SPIN_SOURCE_CELL = (
    "%BLOCK LATTICE_CART\n2.87 0 0\n0 2.87 0\n0 0 2.87\n%ENDBLOCK LATTICE_CART\n"
    "%BLOCK POSITIONS_FRAC\nFe 0 0 0{spin}\nFe 0.5 0.5 0.5{spin}\n%ENDBLOCK POSITIONS_FRAC\n"
    "KPOINT_MP_GRID 4 4 2\n"
)


# --- energy-barrier sources ---------------------------------------------------


def _serialized_path(
    reactant: MuonSite, product: MuonSite, doc: ProjectDocument, **overrides
) -> dict:
    def ids(site: MuonSite) -> tuple[str, str, str]:
        run = doc.runs[site.relaxation_run_id]
        structure_id = doc.results[run.result_id].derived_structure_ids[0]
        return str(run.id), str(run.job_id), str(structure_id)

    reactant_run, reactant_job, reactant_structure = ids(reactant)
    product_run, product_job, product_structure = ids(product)
    source = {
        "key": f"{reactant.id}:{product.id}:1",
        "path_index": 1,
        "reactant_site_id": str(reactant.id),
        "product_site_id": str(product.id),
        "reactant_run_id": reactant_run,
        "product_run_id": product_run,
        "reactant_job_id": reactant_job,
        "product_job_id": product_job,
        "reactant_structure_id": reactant_structure,
        "product_structure_id": product_structure,
        "path_start_fractional": [0.25, 0.25, 0.25],
        "path_end_fractional": [0.75, 0.25, 0.25],
        "path_length_ang": 2.5,
    }
    source.update(overrides)
    return source


class TestSourceCandidatesQuantumAndBarrierPaths:
    # --- serialized source fields -------------------------------------------------

    def test_uuid_from_source_parses_valid_ids_only(self) -> None:
        value = uuid4()
        assert uuid_from_source({"id": str(value)}, "id") == value
        assert uuid_from_source({"id": "not-a-uuid"}, "id") is None
        assert uuid_from_source({"id": "  "}, "id") is None
        assert uuid_from_source({"id": 12}, "id") is None
        assert uuid_from_source({}, "id") is None

    def test_fractional_triplet_from_source_requires_three_numbers(self) -> None:
        assert fractional_triplet_from_source({"p": [0, "0.5", 1]}, "p") == (0.0, 0.5, 1.0)
        with pytest.raises(ValueError, match="three fractional coordinates for p"):
            fractional_triplet_from_source({"p": [0, 1]}, "p")
        with pytest.raises(ValueError):
            fractional_triplet_from_source({"p": (0, 0, 0)}, "p")

    def test_float_from_source_and_coerce_fractional_triplet(self) -> None:
        assert float_from_source({"x": "2.5"}, "x") == 2.5
        assert float_from_source({"x": "abc"}, "x") is None
        assert float_from_source({}, "x") is None
        assert coerce_fractional_triplet((1, 2, 3)) == (1.0, 2.0, 3.0)
        assert coerce_fractional_triplet([1, "x", 3]) is None
        assert coerce_fractional_triplet([1, 2]) is None

    @pytest.mark.parametrize(
        ("stage", "mapping"),
        [
            (WorkflowStage.QUANTUM_CORRECTIONS, "phonon_job_ids_by_label"),
            (WorkflowStage.QUANTUM_CORRECTIONS, "singlepoint_job_ids_by_label"),
            (WorkflowStage.HYPERFINE_COUPLING, "job_ids_by_label"),
            (WorkflowStage.ENERGY_BARRIERS, "job_ids_by_label"),
        ],
    )
    def test_dashboard_charges_follow_saved_sources_even_with_identical_labels(
        self, document, stage, mapping
    ):
        service = ProjectService()
        source = service.add_job(
            document,
            label="Site 1",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type(MUONIUM_CHARGE_STATE),
        )
        run = CalculationRun(job_id=source.id)
        document.runs[run.id] = run
        first, second, third, unknown = [
            Job(label="Site 1", workflow_stage=stage) for _ in range(4)
        ]
        for job in (first, second, third, unknown):
            document.jobs[job.id] = job
        link = (
            "reactant_job_id"
            if stage == WorkflowStage.ENERGY_BARRIERS
            else "source_relaxation_job_id"
        )
        definition = CalculationDefinition(
            workflow_stage=stage,
            parameters={
                mapping: {
                    "one": str(first.id),
                    "two": str(second.id),
                    "three": str(third.id),
                    "unknown": str(unknown.id),
                },
                "configuration": {
                    "sources": [
                        {"key": "one", "charge_state": POSITIVE_MUON_CHARGE_STATE},
                        {"key": "two", link: str(source.id)},
                        {"key": "three", link.replace("job_id", "run_id"): str(run.id)},
                        {"key": "unknown", "charge_state": "invalid"},
                    ]
                },
            },
        )
        document.calculations[definition.id] = definition
        service.save_project(document)
        restored = service.load_project(document.project_root)
        assert job_charge_states(restored, restored.jobs.values()) == {
            source.id: MUONIUM_CHARGE_STATE,
            first.id: POSITIVE_MUON_CHARGE_STATE,
            second.id: MUONIUM_CHARGE_STATE,
            third.id: MUONIUM_CHARGE_STATE,
        }

    def test_charge_state_for_job_reads_muon_relaxation_calc_types(self) -> None:
        assert charge_state_for_job(None) is None
        assert (
            charge_state_for_job(Job(calc_type=muon_relaxation_calc_type(MUONIUM_CHARGE_STATE)))
            == MUONIUM_CHARGE_STATE
        )
        assert (
            charge_state_for_job(
                Job(calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE))
            )
            == POSITIVE_MUON_CHARGE_STATE
        )
        assert charge_state_for_job(Job(calc_type="castep_cutoff")) is None

    # --- quantum-corrections sources ----------------------------------------------

    def test_queries_return_nothing_without_a_document(self) -> None:
        assert eligible_quantum_source_candidates(None) == []
        assert quantum_source_candidate_by_key(None, "x") is None
        assert energy_barrier_generated_sources(None) == []
        assert eligible_energy_barrier_source_candidates(None) == []
        assert enumerate_energy_barrier_source_candidates(None, "a", "b") == []
        assert energy_barrier_neb_source_candidates(None) == []
        assert completed_energy_barrier_neb_candidates(None) == []
        assert (
            completed_muon_relaxation_sources(
                None, [], run_for_job=lambda _id: None, total_energy_for_job=lambda _id: None
            )
            == []
        )
        assert completed_pristine_relaxation_jobs(None, [], {}, run_for_job=lambda _id: None) == []

    def test_eligible_quantum_sources_skip_ineligible_sites(
        self, document: ProjectDocument
    ) -> None:
        eligible = _add_relaxed_source(document, "A", energy=-10.0)
        unrelaxed = MuonSite(label="generated", status="generated")
        document.sites[unrelaxed.id] = unrelaxed
        orphan = MuonSite(label="orphan", status="relaxed", relaxation_run_id=uuid4())
        document.sites[orphan.id] = orphan

        candidates = eligible_quantum_source_candidates(document)

        assert [candidate.key for candidate in candidates] == [str(eligible.id)]
        candidate = candidates[0]
        assert candidate.site is eligible
        assert candidate.run.id == eligible.relaxation_run_id
        assert "H:mu" in candidate.structure.species
        assert quantum_source_candidate_by_key(document, str(eligible.id)) == candidate
        assert quantum_source_candidate_by_key(document, "missing") is None

    def test_eligible_quantum_sources_order_by_charge_state_then_relative_energy(
        self,
        document: ProjectDocument,
    ) -> None:
        high = _add_relaxed_source(document, "high", energy=-9.0)
        low = _add_relaxed_source(document, "low", energy=-10.0)
        unknown = _add_relaxed_source(document, "unknown", energy=None)
        muonium = _add_relaxed_source(
            document, "mu", energy=-50.0, charge_state=MUONIUM_CHARGE_STATE
        )

        ordered = [candidate.site for candidate in eligible_quantum_source_candidates(document)]

        # "muonium" sorts before "positive_muon"; within a charge state the lowest
        # relative energy comes first and sources without an energy go last.
        assert ordered == [muonium, low, high, unknown]

    def test_quantum_source_relative_energies_group_by_charge_state_and_cell(
        self,
        document: ProjectDocument,
    ) -> None:
        a = _add_relaxed_source(document, "A", energy=-10.0)
        b = _add_relaxed_source(document, "B", energy=-9.5)
        supercell = _add_relaxed_source(document, "S", energy=-40.0, extra_species=("Si", "Si"))
        muonium = _add_relaxed_source(document, "M", energy=-8.0, charge_state=MUONIUM_CHARGE_STATE)

        relative = quantum_source_relative_energies(eligible_quantum_source_candidates(document))

        assert relative[str(a.id)] == pytest.approx(0.0)
        assert relative[str(b.id)] == pytest.approx(0.5)
        assert relative[str(supercell.id)] == pytest.approx(0.0)
        assert relative[str(muonium.id)] == pytest.approx(0.0)

    def test_quantum_source_corrected_energies_add_the_zpe_within_each_group(
        self,
        document: ProjectDocument,
    ) -> None:
        """Hand-checked: E + ZPE, less the lowest such sum with the same charge state and cell.

        A and B are the GdRu2Si2 sites to three decimals: dE +0.257, ZPE 0.558 and 0.654, so
        B is (-10.000 + 0.257 + 0.654) - (-10.000 + 0.558) = +0.353 eV above A.
        """

        a = _add_relaxed_source(document, "A", energy=-10.0)
        b = _add_relaxed_source(document, "B", energy=-9.743)
        unrun = _add_relaxed_source(document, "unrun", energy=-11.0)
        no_energy = _add_relaxed_source(document, "no energy", energy=None)
        supercell = _add_relaxed_source(document, "S", energy=-40.0, extra_species=("Si", "Si"))
        muonium_low = _add_relaxed_source(
            document, "M1", energy=-8.0, charge_state=MUONIUM_CHARGE_STATE
        )
        muonium_high = _add_relaxed_source(
            document, "M2", energy=-8.1, charge_state=MUONIUM_CHARGE_STATE
        )

        corrected = quantum_source_corrected_relative_energies(
            eligible_quantum_source_candidates(document),
            {
                str(a.id): 0.558,
                str(b.id): 0.654,
                str(no_energy.id): 0.5,
                str(supercell.id): 0.6,
                # The lower classical site carries 0.3 eV more ZPE: the order swaps.
                str(muonium_low.id): 0.5,
                str(muonium_high.id): 0.8,
            },
        )

        assert corrected.values[str(a.id)] == pytest.approx(0.0)
        assert corrected.values[str(b.id)] == pytest.approx(0.353)
        assert corrected.values[str(unrun.id)] is None
        assert corrected.values[str(no_energy.id)] is None
        assert corrected.values[str(supercell.id)] is None
        assert corrected.values[str(muonium_low.id)] == pytest.approx(0.0)
        assert corrected.values[str(muonium_high.id)] == pytest.approx(0.2)
        assert corrected.zero_from_flagged == frozenset()

    def test_a_flagged_site_cannot_set_the_zero_of_its_group(
        self, document: ProjectDocument
    ) -> None:
        """Hand-checked: A's sum -9.442 is the zero, so saddle S at -9.8 + 0.2 = -9.6 reads -0.158.

        Without the rule S would be the zero and A would read +0.158.
        """

        a = _add_relaxed_source(document, "A", energy=-10.0)
        b = _add_relaxed_source(document, "B", energy=-9.743)
        saddle = _add_relaxed_source(document, "S", energy=-9.8)

        corrected = quantum_source_corrected_relative_energies(
            eligible_quantum_source_candidates(document),
            {str(a.id): 0.558, str(b.id): 0.654, str(saddle.id): 0.2},
            flagged_keys={str(saddle.id)},
        )

        assert corrected.values[str(a.id)] == pytest.approx(0.0)
        assert corrected.values[str(b.id)] == pytest.approx(0.353)
        assert corrected.values[str(saddle.id)] == pytest.approx(-0.158)
        assert corrected.zero_from_flagged == frozenset()

    def test_a_group_of_only_flagged_sites_falls_back_to_them(
        self, document: ProjectDocument
    ) -> None:
        """Hand-checked within muonium: (-8.0 + 0.5) - (-8.1 + 0.2) = +0.4; the other group is unaffected."""

        plain = _add_relaxed_source(document, "A", energy=-10.0)
        low = _add_relaxed_source(document, "M1", energy=-8.1, charge_state=MUONIUM_CHARGE_STATE)
        high = _add_relaxed_source(document, "M2", energy=-8.0, charge_state=MUONIUM_CHARGE_STATE)

        corrected = quantum_source_corrected_relative_energies(
            eligible_quantum_source_candidates(document),
            {str(plain.id): 0.5, str(low.id): 0.2, str(high.id): 0.5},
            flagged_keys={str(low.id), str(high.id)},
        )

        assert corrected.values[str(plain.id)] is None
        assert corrected.values[str(low.id)] == pytest.approx(0.0)
        assert corrected.values[str(high.id)] == pytest.approx(0.4)
        assert corrected.zero_from_flagged == {str(low.id), str(high.id)}

    def test_fewer_than_two_comparable_results_in_a_group_are_not_ranked(
        self,
        document: ProjectDocument,
    ) -> None:
        """A 1-site group or partial completion yields ``None`` and never enters ``zero_from_flagged``."""

        low = _add_relaxed_source(document, "A", energy=-10.0)
        high = _add_relaxed_source(document, "B", energy=-9.743)
        no_energy = _add_relaxed_source(document, "C", energy=None)
        sole_flagged = _add_relaxed_source(
            document, "M1", energy=-8.1, charge_state=MUONIUM_CHARGE_STATE
        )

        corrected = quantum_source_corrected_relative_energies(
            eligible_quantum_source_candidates(document),
            {
                # Only higher-energy B has a result in muon_plus (C has no finite energy).
                str(high.id): 0.654,
                str(no_energy.id): 0.500,
                # M1 is the only site in muonium and is flagged.
                str(sole_flagged.id): 0.200,
            },
            flagged_keys={str(sole_flagged.id)},
        )

        assert corrected.values[str(low.id)] is None
        assert corrected.values[str(high.id)] is None
        assert corrected.values[str(no_energy.id)] is None
        assert corrected.values[str(sole_flagged.id)] is None
        assert corrected.zero_from_flagged == frozenset()

    def test_a_recorded_source_run_decides_whatever_the_timestamps(
        self, document: ProjectDocument
    ) -> None:
        site = _add_relaxed_source(document, "A", energy=-10.0)
        later = _T0 + timedelta(hours=1)
        _state, candidate = _state_of(document, site)

        state, _ = _state_of(
            document, site, recorded=str(candidate.run.id), submitted=_T0, relaxed=later
        )
        assert state is PhononZpeSource.CURRENT
        state, _ = _state_of(document, site, recorded=str(uuid4()), created=later, relaxed=_T0)
        assert state is PhononZpeSource.EARLIER

    def test_an_unrecorded_source_run_is_settled_only_where_the_timestamps_prove_it(
        self,
        document: ProjectDocument,
    ) -> None:
        site = _add_relaxed_source(document, "A", energy=-10.0)
        hour = timedelta(hours=1)

        # Finished before the job existed: every input the job ever wrote read this run.
        state, _ = _state_of(document, site, created=_T0 + hour, relaxed=_T0)
        assert state is PhononZpeSource.CURRENT
        # Finished after the job's last submission: the job cannot have read it. A naive stamp is UTC.
        state, _ = _state_of(document, site, submitted=_T0.replace(tzinfo=None), relaxed=_T0 + hour)
        assert state is PhononZpeSource.EARLIER
        # The relaxation job's own stamp stands in for its run's.
        state, _ = _state_of(document, site, submitted=_T0, relaxed=None, job_relaxed=_T0 + hour)
        assert state is PhononZpeSource.EARLIER
        # Finished between the two: a resubmission need not have rewritten the inputs.
        state, _ = _state_of(document, site, submitted=_T0 + 2 * hour, relaxed=_T0 + hour)
        assert state is PhononZpeSource.UNCONFIRMED

    @pytest.mark.parametrize("submitted", [None, _T0 + timedelta(hours=2)], ids=["unsent", "sent"])
    def test_a_source_run_with_no_relaxation_stamp_is_unconfirmed(
        self, document: ProjectDocument, submitted
    ) -> None:
        site = _add_relaxed_source(document, "A", energy=-10.0)

        state, _ = _state_of(document, site, submitted=submitted, relaxed=None)

        assert state is PhononZpeSource.UNCONFIRMED

    def test_a_source_run_after_an_unsent_job_was_created_is_unconfirmed(
        self,
        document: ProjectDocument,
    ) -> None:
        site = _add_relaxed_source(document, "A", energy=-10.0)

        state, _ = _state_of(document, site, relaxed=_T0 + timedelta(hours=1))

        assert state is PhononZpeSource.UNCONFIRMED

    def test_quantum_source_labels_deduplicate_in_candidate_order(
        self, document: ProjectDocument
    ) -> None:
        first = _add_relaxed_source(document, "site", energy=-10.0)
        second = _add_relaxed_source(document, "site", energy=-9.0)
        unlabelled = _add_relaxed_source(document, "", energy=-8.0, job_label="")

        labels = quantum_source_labels_by_key(eligible_quantum_source_candidates(document))

        assert labels == {
            str(first.id): "site",
            str(second.id): "site_2",
            str(unlabelled.id): "site_3",
        }

    def test_charge_state_label_for_job_names_muon_relaxations_only(self) -> None:
        assert (
            charge_state_label_for_job(
                Job(calc_type=muon_relaxation_calc_type(MUONIUM_CHARGE_STATE))
            )
            == "muonium"
        )
        assert charge_state_label_for_job(
            Job(calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE))
        ) == ("positive muon")
        assert charge_state_label_for_job(Job(calc_type="castep_uep_source")) == ""
        assert charge_state_label_for_job(None) == ""

    def test_quantum_source_labels_seed_names_and_stored_sources(
        self, document: ProjectDocument
    ) -> None:
        first = _add_relaxed_source(document, "site", energy=-10.0)
        second = _add_relaxed_source(
            document, "site", energy=-9.0, charge_state=POSITIVE_MUON_CHARGE_STATE
        )
        second_candidate = quantum_source_candidate_by_key(document, str(second.id))
        assert second_candidate is not None
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon_set",
            parameters={"job_seed_names_by_label": {str(first.id): " quantum_kept "}},
        )

        assert quantum_source_label(document, second_candidate) == "site_2"
        assert quantum_seed_name_for_key(document, definition, str(first.id)) == "quantum_kept"
        assert quantum_seed_name_for_key(document, definition, str(second.id)) == "quantum_site_2"
        assert quantum_seed_name_for_key(document, None, "missing") == "quantum"
        stored = serialize_quantum_sources(document, [second.id, uuid4()])
        assert stored == [
            {
                "key": str(second.id),
                "site_id": str(second.id),
                "source_relaxation_run_id": str(second_candidate.run.id),
                "source_relaxation_job_id": str(second_candidate.job.id),
                "relaxed_structure_id": str(second_candidate.structure.id),
                "label": "site_2",
                "charge_state": POSITIVE_MUON_CHARGE_STATE,
            }
        ]

    def test_follow_on_rows_inherit_the_source_relaxation_functional(self, tmp_path: Path) -> None:
        job = _relaxation_job_with_inputs(
            tmp_path,
            param="TASK : GEOMETRYOPTIMIZATION\nXC_FUNCTIONAL : PBESOL\nCUT_OFF_ENERGY : 650 eV\n",
        )

        values = source_relaxation_parameter_values(job, lambda _job: tmp_path / job.label)

        assert values["xc_functional"] == "PBESOL"
        assert values["cut_off_energy"].value == pytest.approx(650.0)

    @pytest.mark.parametrize(
        ("param_lines", "cell_spin", "expected"),
        [
            pytest.param("SPIN_POLARISED : TRUE\n", "", True, id="explicit-english-spelling"),
            pytest.param("SPIN_POLARIZED : FALSE\n", " SPIN=2", False, id="explicit-false-wins"),
            pytest.param("", " SPIN=2", True, id="implied-by-atomic-spins"),
            pytest.param("SPIN : -2\n", "", True, id="implied-by-net-spin"),
            pytest.param("", "", False, id="not-spin-polarised"),
        ],
    )
    def test_follow_on_rows_inherit_the_source_relaxation_spin_treatment(
        self, tmp_path: Path, param_lines: str, cell_spin: str, expected: bool
    ) -> None:
        job = _relaxation_job_with_inputs(
            tmp_path,
            param="TASK : GEOMETRYOPTIMIZATION\n" + param_lines,
            cell=_SPIN_SOURCE_CELL.format(spin=cell_spin),
        )

        values = source_relaxation_parameter_values(job, lambda _job: tmp_path / job.label)

        assert values["spin_polarized"] is expected
        assert values["kpoint_mp_grid"] == (4, 4, 2)

    @pytest.mark.parametrize(
        ("charge_state", "expected"),
        [(MUONIUM_CHARGE_STATE, {"spin_polarized": True}), (POSITIVE_MUON_CHARGE_STATE, {})],
    )
    def test_unreadable_source_param_defaults_only_muonium_to_spin_polarised(
        self, tmp_path: Path, charge_state: str, expected: dict[str, object]
    ) -> None:
        job = _relaxation_job_with_inputs(
            tmp_path, param=None, calc_type=muon_relaxation_calc_type(charge_state)
        )

        assert (
            source_relaxation_parameter_values(job, lambda _job: tmp_path / job.label) == expected
        )
        assert source_relaxation_parameter_values(job, lambda _job: None) == {}
        # What the files show, for a fact about the run: no default is assumed.
        observed = source_relaxation_parameter_values(
            job, lambda _job: tmp_path / job.label, observed_only=True
        )
        assert observed == {}

    def test_generated_sources_merge_form_state_and_definitions(
        self, document: ProjectDocument
    ) -> None:
        document.ui_state["energy_barriers_form"] = {
            "generated_sources": [{"key": "a", "label": "form"}, {"key": "b"}, "junk"],
        }
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            parameters={
                "configuration": {"sources": [{"key": "a", "label": "definition"}, {"key": "c"}]}
            },
        )
        other = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type="castep_nudged_elastic_band_set",
            parameters={"configuration": {"sources": [{"key": "ignored"}]}},
        )
        document.calculations[definition.id] = definition
        document.calculations[other.id] = other

        sources = energy_barrier_generated_sources(document)

        assert [source["key"] for source in sources] == ["a", "b", "c"]
        assert sources[0]["label"] == "definition"
        assert [candidate.key for candidate in energy_barrier_neb_source_candidates(document)] == [
            "a",
            "b",
            "c",
        ]

    def test_eligible_energy_barrier_sources_rebuild_endpoints(
        self, document: ProjectDocument
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        valid = _serialized_path(reactant, product, document)
        missing_site = _serialized_path(
            reactant, product, document, key="gone", product_site_id=str(uuid4())
        )
        bad_id = _serialized_path(reactant, product, document, key="bad", reactant_run_id="nope")
        bad_path = _serialized_path(
            reactant, product, document, key="path", path_end_fractional=[1, 2]
        )
        document.ui_state["energy_barriers_form"] = {
            "generated_sources": [valid, missing_site, bad_id, bad_path],
        }

        candidates = eligible_energy_barrier_source_candidates(document)

        assert [candidate.key for candidate in candidates] == [valid["key"]]
        candidate = candidates[0]
        assert candidate.reactant.site is reactant
        assert candidate.product.site is product
        assert candidate.reactant.key == str(reactant.id)
        assert candidate.path.end_fractional == (0.75, 0.25, 0.25)
        assert candidate.path.length_ang == 2.5
        assert candidate.path_index == 1

    def test_enumerate_energy_barrier_paths_between_two_sources(
        self, document: ProjectDocument
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        muonium = _add_relaxed_source(document, "M", energy=-9.0, charge_state=MUONIUM_CHARGE_STATE)

        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id)
        )

        assert candidates
        assert [candidate.path_index for candidate in candidates] == list(
            range(1, len(candidates) + 1)
        )
        assert candidates[0].key == f"{reactant.id}:{product.id}:1"
        assert candidates[0].reactant.site is reactant
        assert (
            enumerate_energy_barrier_source_candidates(document, str(reactant.id), str(muonium.id))
            == []
        )
        assert (
            enumerate_energy_barrier_source_candidates(document, str(reactant.id), "missing") == []
        )

    def test_regenerated_paths_keep_the_keys_of_equivalent_stored_paths(
        self,
        document: ProjectDocument,
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id), max_distance_ang=4.0
        )
        assert len(candidates) >= 2
        stored = serialize_energy_barrier_source_candidates(candidates[:1])[0]
        # The same hop shifted by the body-centring translation: equivalent, but not
        # the coordinates generation picks.
        stored["path_start_fractional"] = [
            (value + 0.5) % 1.0 for value in stored["path_start_fractional"]
        ]
        stored["path_end_fractional"] = [
            (value + 0.5) % 1.0 for value in stored["path_end_fractional"]
        ]
        stored.update(key="kept-key", path_index=7)
        stale = dict(stored, key="stale", path_index=9, path_end_fractional=[0.25, 0.75, 0.6])

        kept = keep_stored_path_keys(document, candidates, [stored, stale]).candidates

        assert (kept[0].key, kept[0].path_index) == ("kept-key", 7)
        # The stale path is replaced, so new paths number on from the matched one.
        assert [candidate.path_index for candidate in kept[1:]] == list(range(8, 7 + len(kept)))
        assert [
            candidate.path_index
            for candidate in keep_stored_path_keys(
                document, candidates, [stored, stale], durable_keys={"stale"}
            ).candidates[1:]
        ] == list(range(10, 9 + len(kept)))
        assert keep_stored_path_keys(document, candidates, []).candidates == candidates
        assert keep_stored_path_keys(document, [], [stored]).candidates == []

    def test_regenerated_paths_prefer_durable_matches_and_avoid_kept_keys(
        self,
        document: ProjectDocument,
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id), max_distance_ang=4.0
        )
        first = serialize_energy_barrier_source_candidates(candidates[:1])[0]
        plain = dict(first, key="plain", path_index=1)
        with_job = dict(first, key="with-job", path_index=2)
        # A path kept for its job but stored without a number still holds its key.
        legacy = dict(
            first, key=f"{reactant.id}:{product.id}:3", path_end_fractional=[0.5, 0.5, 0.9]
        )
        del legacy["path_index"]
        # A path stored for another relaxed cell is never compared by position.
        other_cell = dict(first, key="other-cell", path_index=4, reactant_structure_id="elsewhere")

        regenerated = keep_stored_path_keys(
            document,
            candidates,
            [plain, with_job, legacy, other_cell],
            durable_keys={"with-job", legacy["key"], "other-cell"},
        )
        kept = regenerated.candidates

        assert kept[0].key == "with-job"
        new_keys = [candidate.key for candidate in kept[1:]]
        assert legacy["key"] not in new_keys
        assert "other-cell" not in new_keys
        assert len(set(new_keys)) == len(new_keys)

    def test_regeneration_leaves_a_legacy_hop_of_the_other_charge_state_alone(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.services.source_candidates import quantum_source_candidate_by_key

        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        muonium = _add_relaxed_source(document, "M", energy=-9.0, charge_state=MUONIUM_CHARGE_STATE)
        muonium_job = quantum_source_candidate_by_key(document, str(muonium.id)).job
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id), max_distance_ang=4.0
        )
        first = serialize_energy_barrier_source_candidates(candidates[:1])[0]
        unmatched = dict(first, path_end_fractional=[0.5, 0.5, 0.9])
        del unmatched["charge_state"]
        # Saved without a charge state: its endpoint job says which charge state it is.
        positive = dict(unmatched, key="positive", path_index=5)
        other = dict(unmatched, key="muonium", path_index=6, reactant_job_id=str(muonium_job.id))

        regenerated = keep_stored_path_keys(
            document, candidates, [positive, other], durable_keys={"positive", "muonium"}
        )

        assert set(regenerated.invalid_reasons) == {"positive"}

    def test_judging_stored_hops_checks_each_hop_by_itself(self, document: ProjectDocument) -> None:
        from copy import deepcopy

        from mufinder.services.source_candidates import judge_stored_hops

        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id), max_distance_ang=4.0
        )
        first = serialize_energy_barrier_source_candidates(candidates[:1])[0]
        unreachable_end = [0.5, 0.5, 0.9]
        # Within 1e-4 in each coordinate, as NEB endpoint alignment compares, though
        # further than 1e-4 in distance.
        nudged = dict(
            first,
            key="nudged",
            path_start_fractional=[value + 8e-5 for value in first["path_start_fractional"][:2]]
            + [first["path_start_fractional"][2]],
        )
        no_index = dict(first, key="no-index", path_end_fractional=unreachable_end)
        del no_index["path_index"]
        # A hop from an earlier relaxation of the initial site is judged against it.
        earlier = deepcopy(document.structures[UUID(first["reactant_structure_id"])])
        earlier.id = uuid4()
        document.structures[earlier.id] = earlier
        older = dict(
            first,
            key="older",
            reactant_structure_id=str(earlier.id),
            path_end_fractional=unreachable_end,
        )
        # One unreadable hop does not keep the others from being judged.
        unreadable = dict(first, key="unreadable", path_start_fractional=["NaN", 0.0, 0.0])

        judged = judge_stored_hops(
            document,
            [nudged, no_index, older, unreadable],
            reactant_site_id=first["reactant_site_id"],
            product_site_id=first["product_site_id"],
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            durable_keys={"nudged", "no-index", "older", "unreadable"},
        )

        assert judged.valid_keys == {"nudged"}
        assert set(judged.invalid_reasons) == {"no-index", "older"}
        assert judged.invalid_reasons["older"].startswith(
            "Not listed by Add hops: this hop is not valid under crystal symmetry. Its final position"
        )

    def test_stored_hops_are_not_judged_when_no_symmetry_is_found(
        self, document: ProjectDocument, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mufinder.services.source_candidates as module
        from mufinder.services.source_candidates import judge_stored_hops

        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id), max_distance_ang=4.0
        )
        first = serialize_energy_barrier_source_candidates(candidates[:1])[0]
        invalid = dict(first, key="invalid", path_end_fractional=[0.5, 0.5, 0.9])
        monkeypatch.setattr(module, "hop_symmetry_operations", lambda *_args, **_kwargs: None)

        judged = judge_stored_hops(
            document,
            [dict(first, key="valid"), invalid],
            reactant_site_id=first["reactant_site_id"],
            product_site_id=first["product_site_id"],
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            durable_keys={"valid", "invalid"},
        )

        assert judged.invalid_reasons == {}
        assert judged.valid_keys == frozenset()

    def test_an_invalid_stored_hop_does_not_take_a_listed_hops_key(
        self, document: ProjectDocument, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mufinder.services.source_candidates as module

        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id), max_distance_ang=4.0
        )
        stored = dict(serialize_energy_barrier_source_candidates(candidates[:1])[0], key="stored")
        # Operations kept only within the spin tolerance need not be a group, so a hop can
        # match a listed family while its end is no image of the relaxed site.
        monkeypatch.setattr(
            module,
            "hop_endpoints_reachable",
            lambda *, hops, **_kwargs: [(True, False)] * len(hops),
        )

        regenerated = keep_stored_path_keys(document, candidates, [stored], durable_keys={"stored"})

        assert "stored" in regenerated.invalid_reasons
        assert "stored" not in [candidate.key for candidate in regenerated.candidates]
        assert regenerated.candidates[0].path == candidates[0].path

    def test_hop_symmetry_follows_the_host_spins_and_charge_state(
        self, document: ProjectDocument
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        muonium = _add_relaxed_source(document, "M", energy=-9.0, charge_state=MUONIUM_CHARGE_STATE)
        host = _host(document)

        plain = energy_barrier_hop_symmetry(document, str(reactant.id))
        assert plain is not None and plain.label == "crystal symmetry"
        host.properties["atomic_spins"] = [2.0, -2.0]
        positive = energy_barrier_hop_symmetry(document, str(reactant.id))
        neutral = energy_barrier_hop_symmetry(document, str(muonium.id))
        assert positive is not None and not positive.lowers_crystal_symmetry
        assert neutral is not None and neutral.lowers_crystal_symmetry
        assert neutral.label == "spin-preserving symmetry"
        # Spins that do not match the host's atoms are not used, and the label says why.
        host.properties["atomic_spins"] = [2.0]
        mismatched = energy_barrier_hop_symmetry(document, str(reactant.id))
        assert mismatched is not None
        assert mismatched.label == "crystal symmetry (host spins do not match its atoms)"
        host.properties["atomic_spins"] = [2.0, -2.0]
        # A strained cell, which hop enumeration refuses, gets no symmetry note either.
        from mufinder.services.source_candidates import quantum_source_candidate_by_key

        strained = quantum_source_candidate_by_key(document, str(reactant.id)).structure
        strained.lattice_vectors = [
            [value * 1.01 for value in row] for row in strained.lattice_vectors
        ]
        assert energy_barrier_hop_symmetry(document, str(reactant.id)) is None
        assert energy_barrier_hop_symmetry(document, "missing") is None
        assert energy_barrier_hop_symmetry(document, "") is None
        assert energy_barrier_hop_symmetry(None, str(reactant.id)) is None

    def test_hop_copies_are_the_science_copies_in_angstrom(self, document: ProjectDocument) -> None:
        from mufinder.science.energy_barriers import hop_cartesian_vector, hop_symmetry_copies

        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidate = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id)
        )[0]
        frame = candidate.reactant.structure
        lattice = np.asarray(frame.lattice_vectors, dtype=float)
        start = np.asarray(candidate.path.start_fractional) @ lattice
        end = start + hop_cartesian_vector(
            candidate.path.start_fractional, candidate.path.end_fractional, lattice
        )

        copies = energy_barrier_hop_copies(
            document, frame, start, end, charge_state=POSITIVE_MUON_CHARGE_STATE
        )

        expected = hop_symmetry_copies(
            pristine_structure=_host(document),
            frame_structure=frame,
            start_fractional=start @ np.linalg.inv(lattice),
            end_fractional=end @ np.linalg.inv(lattice),
        )
        assert copies
        assert np.allclose(np.asarray(copies), np.asarray(expected) @ lattice)
        # No copies without a host, or for a cell that is not a supercell of it.
        singular = replace(frame, lattice_vectors=[[1.0, 0.0, 0.0]] * 3)
        assert energy_barrier_hop_copies(document, singular, start, end, charge_state=None) == ()
        assert energy_barrier_hop_copies(None, frame, start, end, charge_state=None) == ()
        document.project.host_structure_id = None
        assert energy_barrier_hop_copies(document, frame, start, end, charge_state=None) == ()

    def test_energy_barrier_form_state_readers(self, document: ProjectDocument) -> None:
        first = _add_relaxed_source(document, "A", energy=-10.0)
        second = _add_relaxed_source(document, "B", energy=-9.0)

        assert energy_barrier_form_state(document) == {}
        assert energy_barrier_max_path_length_text(document) == ""
        assert selected_energy_barrier_endpoint_keys(document) == (str(first.id), str(second.id))

        document.ui_state["energy_barriers_form"] = {
            "max_path_length_ang": 4.25,
            "selected_product_key": str(first.id),
        }
        state = energy_barrier_form_state(document)
        state["changed"] = True
        assert "changed" not in document.ui_state["energy_barriers_form"]  # a copy
        assert energy_barrier_max_path_length_text(document) == "4.25"
        assert selected_energy_barrier_endpoint_keys(document) == (str(first.id), str(first.id))
        # A stored endpoint the pickers do not offer falls back to the offered keys.
        document.ui_state["energy_barriers_form"] = {
            "selected_reactant_key": str(first.id),
            "selected_product_key": str(second.id),
        }
        assert selected_energy_barrier_endpoint_keys(document, [str(second.id)]) == (
            str(second.id),
            str(second.id),
        )
        assert selected_energy_barrier_endpoint_keys(document, [str(second.id), str(first.id)]) == (
            str(first.id),
            str(second.id),
        )
        assert selected_energy_barrier_endpoint_keys(document, []) == ("", "")
        document.ui_state["energy_barriers_form"] = {"max_path_length_ang": "far"}
        assert energy_barrier_max_path_length_text(document) == ""
        assert energy_barrier_form_state(None) == {}

    def test_generated_paths_serialize_label_and_preview(self, document: ProjectDocument) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id)
        )
        first = candidates[0]

        assert energy_barrier_source_label(first) == "A_to_B_path1"
        stored = serialize_energy_barrier_source_candidates(candidates)[0]
        assert stored["key"] == first.key
        assert stored["label"] == "A_to_B_path1"
        assert stored["charge_state"] == POSITIVE_MUON_CHARGE_STATE
        assert stored["path_start_fractional"] == list(first.path.start_fractional)

        preview = energy_barrier_path_preview_structure(document, first)
        assert preview.label == "A_to_B_path1 preview"
        assert preview.origin == "energy_barriers_path_preview"
        assert preview.parent_structure_id == document.project.host_structure_id
        with pytest.raises(ValueError, match="No project document"):
            energy_barrier_path_preview_structure(None, first)
        document.project.host_structure_id = None
        with pytest.raises(ValueError, match="pristine host structure is required"):
            energy_barrier_path_preview_structure(document, first)

    def test_a_drifted_hop_and_its_preview_are_in_the_initial_cells_frame(
        self,
        document: ProjectDocument,
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        undrifted = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id)
        )
        # The initial endpoint's relaxation left its whole host 0.1 Å along a, and its muon
        # with it; the final endpoint's did not move.
        shift = (0.02, 0.0, 0.0)
        relaxed = next(s for s in document.structures.values() if s.label == "A relaxed")
        relaxed.fractional_positions = [
            [value + offset for value, offset in zip(position, shift, strict=True)]
            for position in relaxed.fractional_positions
        ]

        candidates = enumerate_energy_barrier_source_candidates(
            document, str(reactant.id), str(product.id)
        )
        preview = energy_barrier_path_preview_structure(document, candidates[0])

        # The pristine host is drawn where the initial cell's host is.
        assert [value for position in preview.fractional_positions for value in position] == (
            pytest.approx([0.02, 0.0, 0.0, 0.52, 0.5, 0.5], abs=1e-9)
        )
        # The hops are the undrifted pair's, moved with the initial cell.
        assert len(candidates) == len(undrifted)
        for before, after in zip(undrifted, candidates, strict=True):
            assert after.path.length_ang == pytest.approx(before.path.length_ang, abs=1e-9)
            for name in ("start_fractional", "end_fractional"):
                moved = [
                    (value + offset) % 1.0
                    for value, offset in zip(getattr(before.path, name), shift, strict=True)
                ]
                assert list(getattr(after.path, name)) == pytest.approx(moved, abs=1e-9)

    def test_neb_sources_map_jobs_back_to_their_paths(self, document: ProjectDocument) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-10.0)
        product = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        path = _serialized_path(reactant, product, document)
        document.ui_state["energy_barriers_form"] = {"generated_sources": [path, {"key": "other"}]}
        job = Job(label="barrier_neb", calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type="castep_nudged_elastic_band_set",
            parameters={
                "job_ids_by_label": {
                    path["key"]: str(job.id),
                    "other": "not-a-uuid",
                    "gone": str(uuid4()),
                }
            },
        )

        assert serialize_energy_barrier_neb_sources(document, ["missing", path["key"]]) == [path]
        by_job_id = energy_barrier_neb_sources_by_job_id(document, [definition])
        assert by_job_id == {job.id: path}

        completed = SimpleNamespace(job=job)
        assert energy_barrier_neb_result_path_label(document, completed, path) == "A → B"
        assert energy_barrier_neb_result_path_label(document, completed, None) == "barrier_neb"
        reactant.label = ""
        assert energy_barrier_neb_result_path_label(document, completed, path) == "barrier_neb"

    def test_completed_neb_candidates_need_run_and_job(self, document: ProjectDocument) -> None:
        job_b = Job(label="b-neb", calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
        job_a = Job(label="a-neb", calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
        candidates = []
        for job in (job_b, job_a):
            run = CalculationRun(job_id=job.id)
            result = Result(calculation_run_id=run.id, result_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
            document.jobs[job.id] = job
            document.runs[run.id] = run
            document.results[result.id] = result
            candidates.append(result)
        orphan = Result(calculation_run_id=uuid4(), result_type=NUDGED_ELASTIC_BAND_CALC_TYPE)
        other = Result(calculation_run_id=next(iter(document.runs)), result_type="castep_phonon")
        document.results[orphan.id] = orphan
        document.results[other.id] = other

        completed = completed_energy_barrier_neb_candidates(document)

        assert [candidate.job.label for candidate in completed] == ["a-neb", "b-neb"]
        assert completed[0].result is candidates[1]


# --- completed relaxations ----------------------------------------------------


def _relaxation_definition(doc: ProjectDocument, rows: list[dict]) -> CalculationDefinition:
    """A muon-relaxation definition storing ``rows`` (label, charge state, supercell, settings)."""

    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        parameters={
            "configuration": {
                "rows": [
                    {"charge_state": POSITIVE_MUON_CHARGE_STATE, "supercell_matrix": None, **row}
                    for row in rows
                ]
            },
            "job_ids_by_label": {},
        },
    )
    doc.calculations[definition.id] = definition
    return definition


def _completed_relaxation(
    doc: ProjectDocument,
    *,
    muon: tuple[float, float, float] | None = (0.25, 0.25, 0.25),
    data: dict | None = None,
    converged: bool | None = True,
    status: JobStatus = JobStatus.COMPLETED,
    definition: CalculationDefinition | None = None,
    label: str = "job",
) -> tuple[Job, CalculationRun]:
    species = ["Si", "Si"] + (["H:mu"] if muon is not None else [])
    positions = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]] + ([list(muon)] if muon is not None else [])
    structure = Structure(
        label="relaxed",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=species,
        fractional_positions=positions,
    )
    doc.structures[structure.id] = structure
    job = Job(
        label=label,
        **state_fields(status),
        calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE),
    )
    if definition is not None:
        definition.parameters["job_ids_by_label"][label] = str(job.id)
    run = CalculationRun(job_id=job.id, convergence_achieved=converged)
    result = Result(
        calculation_run_id=run.id, data=data or {}, derived_structure_ids=[structure.id]
    )
    run.result_id = result.id
    doc.jobs[job.id] = job
    doc.runs[run.id] = run
    doc.results[result.id] = result
    return job, run


def _sources_for(
    document: ProjectDocument, entries: list[tuple[str, dict]]
) -> list[CompletedRelaxationAnalysisSource]:
    """Analysis sources for one completed relaxation per ``(label, completion keywords)``."""

    runs: dict[UUID, CalculationRun] = {}
    rows = []
    for label, kwargs in entries:
        job, run = _completed_relaxation(document, label=label, **kwargs)
        runs[job.id] = run
        rows.append((label, POSITIVE_MUON_CHARGE_STATE, None, job))
    return completed_muon_relaxation_sources(
        document, rows, run_for_job=runs.get, total_energy_for_job=lambda _id: -1.0
    )


@dataclass
class _Row:
    label: str
    parameter_values: dict = field(default_factory=dict)
    supercell_matrix: tuple | None = None
    fix_all_cell: bool = False


@dataclass
class _State:
    status: str
    job_id: UUID | None
    total_energy: float | None = None
    lattice_a: float | None = None
    lattice_b: float | None = None
    lattice_c: float | None = None
    host_lattice_lengths: tuple[float, float, float] | None = None


# --- one site relaxed in both charge states -----------------------------------


def _relax_in_other_charge_state(
    doc: ProjectDocument,
    site: MuonSite,
    charge_state: str,
    *,
    energy: float,
    muon: tuple[float, float, float] = (0.25, 0.25, 0.25),
) -> Job:
    """Relax ``site`` again in ``charge_state`` and bind the job to it by a muon-relaxation row."""

    scratch = _add_relaxed_source(
        doc, site.label, energy=energy, muon=muon, charge_state=charge_state
    )
    run = doc.runs[scratch.relaxation_run_id]
    doc.results[run.result_id].data = {"total_energy": energy}
    del doc.sites[scratch.id]
    job = doc.jobs[run.job_id]
    bind_muon_relaxation_row(doc, site, job, charge_state)
    return job


def _set_relaxation_output_claim(
    doc: ProjectDocument,
    job: Job,
    output_file: str,
    *,
    created_at: datetime,
    submitted_at: datetime | None = None,
) -> None:
    """Attach ``output_file`` and ownership timestamps to ``job``'s latest run."""

    job.created_at = created_at
    job.submitted_at = submitted_at
    run = latest_run_for_job(doc, job.id)
    assert run is not None and run.result_id is not None
    doc.results[run.result_id].output_files = [output_file]


def _add_unbound_second_charge_job(
    doc: ProjectDocument,
    label: str,
    charge_state: str,
    *,
    energy: float,
    output_file: str,
    created_at: datetime,
    submitted_at: datetime | None = None,
) -> Job:
    """Create a completed muon-relaxation job/run/result with ``output_file`` and no site record."""

    scratch = _add_relaxed_source(doc, label, energy=energy, charge_state=charge_state)
    run = doc.runs[scratch.relaxation_run_id]
    assert run.job_id is not None and run.result_id is not None
    doc.results[run.result_id].data = {"total_energy": energy}
    job = doc.jobs[run.job_id]
    del doc.sites[scratch.id]
    _set_relaxation_output_claim(
        doc, job, output_file, created_at=created_at, submitted_at=submitted_at
    )
    return job


@pytest.fixture(params=[0, 1], ids=["local-utc", "local-utc-plus-one"])
def ownership_local_timezone(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    offset = request.param
    if hasattr(time, "tzset"):
        try:
            with monkeypatch.context() as patch:
                patch.setenv("TZ", f"UTC{-offset}")
                time.tzset()
                yield
        finally:
            time.tzset()
        return

    class LocalDatetime(datetime):
        def timestamp(self) -> float:
            if self.tzinfo is None:
                return self.replace(tzinfo=timezone(timedelta(hours=offset))).timestamp()
            return super().timestamp()

    def parse_datetime(value: str | None) -> datetime | None:
        return None if value is None else LocalDatetime.fromisoformat(value)

    # Windows has no time.tzset. Model local conversion on the decoded timestamps.
    monkeypatch.setattr(project_codec, "parse_datetime", parse_datetime)
    yield


class TestSourceCandidatesRelaxationsAndOutputConflicts:
    def test_completed_muon_relaxation_sources_filter_and_sort(
        self, document: ProjectDocument
    ) -> None:
        runs: dict[UUID, CalculationRun] = {}
        energies: dict[UUID, float | None] = {}
        labels = ["high", "Low", "unknown", "unconverged", "running", "no-muon"]
        definition = _relaxation_definition(document, [{"label": label} for label in labels])

        def add(label: str, energy: float | None, **kwargs) -> tuple[str, str, UUID | None, Job]:
            job, run = _completed_relaxation(document, definition=definition, label=label, **kwargs)
            runs[job.id] = run
            energies[job.id] = energy
            return (label, POSITIVE_MUON_CHARGE_STATE, uuid4(), job)

        high = add("high", -1.0, data={"muon_final_fractional_position_host": [0.1, 0.2, 0.3]})
        low = add("Low", -2.0)
        unknown = add("unknown", None)
        unconverged = add("unconverged", -5.0, converged=False)
        running = add("running", -5.0, status="running")
        no_muon = add("no-muon", -5.0, muon=None)
        rows = [high, low, unknown, unconverged, running, no_muon, high, ("none", "x", None, None)]

        sources = completed_muon_relaxation_sources(
            document,
            rows,
            run_for_job=runs.get,
            total_energy_for_job=energies.get,
        )

        assert [source.job_label for source in sources] == ["Low", "high", "unknown"]
        assert sources[1].folded_fractional_position == (0.1, 0.2, 0.3)
        assert sources[0].folded_fractional_position == pytest.approx((0.25, 0.25, 0.25))
        assert sources[0].site_id == low[2]
        assert sources[0].total_energy_ev == -2.0

    def test_a_result_without_a_host_position_maps_its_supercell_through_the_stored_matrix(
        self,
        document: ProjectDocument,
    ) -> None:
        definition = _relaxation_definition(
            document,
            [{"label": "doubled", "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}],
        )

        sources = _sources_for(
            document, [("doubled", {"muon": (0.3, 0.1, 0.45), "definition": definition})]
        )

        # The supercell coordinate is not a host coordinate: (0.3, 0.1, 0.45) is (0.6, 0.2, 0.9).
        assert sources[0].folded_fractional_position == pytest.approx((0.6, 0.2, 0.9))

    def test_a_result_without_a_host_position_or_its_row_reports_no_position(
        self,
        document: ProjectDocument,
    ) -> None:
        assert _sources_for(document, [("orphan", {"muon": (0.3, 0.1, 0.45)})]) == []

    def test_relaxations_in_different_supercells_or_cut_offs_are_different_calculations(
        self,
        document: ProjectDocument,
    ) -> None:
        definition = _relaxation_definition(
            document,
            [
                {"label": "a", "parameter_values": {"cut_off_energy": 600.0}},
                {"label": "b", "parameter_values": {"cut_off_energy": 600}},
                {"label": "c", "parameter_values": {"cut_off_energy": 800.0}},
                {
                    "label": "e",
                    "parameter_values": {
                        "cut_off_energy": 600.0,
                        "kpoints_list": [[0.0, 0.0, 0.0, 1.0]],
                    },
                },
                {
                    "label": "d",
                    "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                    "parameter_values": {"cut_off_energy": 600.0},
                },
            ],
        )
        data = {"muon_final_fractional_position_host": [0.1, 0.2, 0.3]}
        sources = {
            source.job_label: source
            for source in _sources_for(
                document,
                [(label, {"definition": definition, "data": data}) for label in "abcde"],
            )
        }

        assert not mixes_calculations([sources["a"], sources["b"]])
        assert mixes_calculations([sources["a"], sources["c"]])
        assert mixes_calculations([sources["a"], sources["d"]])
        assert mixes_calculations([sources["a"], sources["e"]])
        assert not mixes_calculations([])
        # A relaxation whose row is unknown is compared by its cell alone.
        (orphan,) = _sources_for(document, [("orphan", {"data": data})])
        assert not mixes_calculations([sources["a"], orphan])
        (bigger,) = _sources_for(document, [("bigger", {"data": data, "muon": None})])
        assert mixes_calculations([orphan, bigger])

    def test_newest_completed_structure_id_picks_the_latest_completion(
        self,
        document: ProjectDocument,
    ) -> None:
        from datetime import UTC, datetime

        from mufinder.services.source_candidates import CompletedPristineJob

        def job(completed_at: datetime | None) -> CompletedPristineJob:
            record = Job(label="pristine", status=JobStatus.COMPLETED, completed_at=completed_at)
            document.jobs[record.id] = record
            return CompletedPristineJob(
                job_id=record.id,
                job_label="pristine",
                structure_id=uuid4(),
                supercell_label="Unit cell",
                status="completed",
                total_energy=None,
                lattice_a=None,
                lattice_b=None,
                lattice_c=None,
                parameter_values={},
            )

        older = job(datetime(2026, 1, 1, tzinfo=UTC))
        newer = job(datetime(2026, 2, 1, tzinfo=UTC))
        unknown = job(None)

        assert (
            newest_completed_structure_id(document, [older, newer, unknown]) == newer.structure_id
        )
        assert newest_completed_structure_id(document, [unknown]) is None
        assert newest_completed_structure_id(None, [newer]) is None

        # Naive UTC (12:00Z) vs offset-aware (+02:00 -> 11:30Z) must normalize before comparison.
        naive_utc = job(datetime(2026, 5, 1, 12, 0))
        offset_earlier = job(datetime(2026, 5, 1, 13, 30, tzinfo=timezone(timedelta(hours=2))))
        assert (
            newest_completed_structure_id(document, [naive_utc, offset_earlier])
            == naive_utc.structure_id
        )
        assert (
            newest_completed_structure_id(document, [offset_earlier, naive_utc])
            == naive_utc.structure_id
        )
        assert (
            newest_completed_structure_id(document, [unknown, offset_earlier, naive_utc])
            == naive_utc.structure_id
        )

        # Equal UTC instants (12:00Z naive vs 14:00+02:00) tie cleanly without raising.
        offset_equal = job(datetime(2026, 5, 1, 14, 0, tzinfo=timezone(timedelta(hours=2))))
        assert (
            newest_completed_structure_id(document, [naive_utc, offset_equal])
            == naive_utc.structure_id
        )
        assert (
            newest_completed_structure_id(document, [offset_equal, naive_utc])
            == offset_equal.structure_id
        )

    def test_pristine_displacement_reference_options_and_default_selection(
        self,
        document: ProjectDocument,
    ) -> None:
        from datetime import UTC

        host = document.structures[document.project.host_structure_id]

        def pristine(
            label: str, completed_at: datetime | None, *, fix_all_cell: bool | None = None
        ) -> CompletedPristineJob:
            record = Job(label=label, status=JobStatus.COMPLETED, completed_at=completed_at)
            document.jobs[record.id] = record
            return CompletedPristineJob(
                job_id=record.id,
                job_label=label,
                structure_id=uuid4(),
                supercell_label="Unit cell",
                status="completed",
                total_energy=None,
                lattice_a=None,
                lattice_b=None,
                lattice_c=None,
                parameter_values={},
                fix_all_cell=fix_all_cell,
            )

        older_fixed = pristine("older_fixed", datetime(2026, 1, 1, tzinfo=UTC), fix_all_cell=True)
        newer_fixed = pristine("newer_fixed", datetime(2026, 3, 1, tzinfo=UTC), fix_all_cell=True)
        free_cell = pristine("free_cell", datetime(2026, 5, 1, tzinfo=UTC), fix_all_cell=False)
        unlisted = pristine("unlisted", datetime(2026, 2, 1, tzinfo=UTC), fix_all_cell=None)

        completed = [older_fixed, newer_fixed, free_cell, unlisted]
        options = pristine_displacement_reference_options(document, completed)

        assert options == [
            (host.id, f"Host structure - {host.label}", False),
            (older_fixed.structure_id, "Pristine relaxed - older_fixed", False),
            (newer_fixed.structure_id, "Pristine relaxed - newer_fixed", False),
            (free_cell.structure_id, "Pristine relaxed - free_cell (free cell; unavailable)", True),
            (unlisted.structure_id, "Pristine relaxed - unlisted", False),
        ]
        # Newest usable fixed-cell pristine wins; newer blocked free-cell is ignored.
        assert (
            default_displacement_reference_id(document, completed, options)
            == newer_fixed.structure_id
        )
        # Fallback to None (host) when only the host or blocked free-cell options exist.
        assert default_displacement_reference_id(document, completed, options[:1]) is None
        assert (
            default_displacement_reference_id(
                document,
                [free_cell],
                pristine_displacement_reference_options(document, [free_cell]),
            )
            is None
        )
        assert pristine_displacement_reference_options(None, completed) == []
        assert default_displacement_reference_id(None, completed, options) is None

    def test_relaxation_sources_for_labels_accepts_keyed_and_bare_labels(self) -> None:
        def source(label: str, charge_state: str) -> CompletedRelaxationAnalysisSource:
            return CompletedRelaxationAnalysisSource(
                job_id=uuid4(),
                job_label=label,
                charge_state=charge_state,
                structure_id=uuid4(),
                site_id=None,
                folded_fractional_position=(0.0, 0.0, 0.0),
                total_energy_ev=None,
            )

        plus = source("a", POSITIVE_MUON_CHARGE_STATE)
        mu = source("a", MUONIUM_CHARGE_STATE)
        other = source("b", POSITIVE_MUON_CHARGE_STATE)
        keyed = f"{muon_charge_state_prefix(MUONIUM_CHARGE_STATE)}:a"

        assert relaxation_sources_for_labels([plus, mu, other], [keyed]) == [mu]
        assert relaxation_sources_for_labels([plus, mu, other], ["b"]) == [other]

    def test_completed_pristine_relaxation_jobs_describe_completed_rows(
        self,
        document: ProjectDocument,
    ) -> None:
        job_unit, run_unit = _completed_relaxation(document, muon=None)
        job_super, run_super = _completed_relaxation(document, muon=None)
        job_orphan, run_orphan = _completed_relaxation(document, muon=None)
        runs = {job_unit.id: run_unit, job_super.id: run_super, job_orphan.id: run_orphan}
        rows = [
            _Row("unit", {"cut_off_energy": 500}, fix_all_cell=True),
            _Row("super", supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 1)), fix_all_cell=False),
        ]
        states = {
            "unit": _State(
                JobStatus.COMPLETED.value,
                job_unit.id,
                total_energy=-3.0,
                lattice_a=5.1,
                host_lattice_lengths=(5.0, 5.0, 5.0),
            ),
            "super": _State(JobStatus.COMPLETED.value, job_super.id),
            "orphan": _State(JobStatus.COMPLETED.value, job_orphan.id),
            "queued": _State("queued", uuid4()),
            "unbound": _State(JobStatus.COMPLETED.value, None),
            "lost": _State(JobStatus.COMPLETED.value, uuid4()),
        }

        completed = completed_pristine_relaxation_jobs(document, rows, states, run_for_job=runs.get)

        assert [job.job_label for job in completed] == ["orphan", "super", "unit"]
        orphan_job, super_job, unit_job = completed
        assert orphan_job.fix_all_cell is None
        assert super_job.supercell_label == "2×2×1"
        assert super_job.fix_all_cell is False
        assert super_job.host_lattice_lengths is None
        assert unit_job.supercell_label == "Unit cell"
        assert unit_job.fix_all_cell is True
        assert unit_job.parameter_values == {"cut_off_energy": 500}
        assert unit_job.total_energy == -3.0
        assert unit_job.lattice_a == 5.1
        assert unit_job.host_lattice_lengths == (5.0, 5.0, 5.0)
        assert (
            unit_job.structure_id == document.results[run_unit.result_id].derived_structure_ids[0]
        )

    def test_completed_pristine_relaxation_jobs_use_saved_supercell_names_and_general_matrices(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.services import supercell_assets

        host = document.structures[document.project.host_structure_id]
        supercell_assets.create_workflow_supercell_asset(
            document,
            workflow_stage=None,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            label="CoF2 2x2x1",
        )
        job_named, run_named = _completed_relaxation(document, muon=None)
        job_general, run_general = _completed_relaxation(document, muon=None)
        runs = {job_named.id: run_named, job_general.id: run_general}
        rows = [
            _Row("named", supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 1))),
            _Row("general", supercell_matrix=((1, 1, 0), (0, 1, 0), (0, 0, 1))),
        ]
        states = {
            "named": _State(JobStatus.COMPLETED.value, job_named.id),
            "general": _State(JobStatus.COMPLETED.value, job_general.id),
        }

        completed = completed_pristine_relaxation_jobs(document, rows, states, run_for_job=runs.get)

        labels = {job.job_label: job.supercell_label for job in completed}
        assert labels == {
            "named": "CoF2 2x2x1",
            "general": "[1,1,0; 0,1,0; 0,0,1]",
        }

    def test_a_site_relaxed_in_both_charge_states_is_a_source_in_each(
        self,
        document: ProjectDocument,
    ) -> None:
        site = _add_relaxed_source(document, "O1", energy=-10.0)
        muonium_job = _relax_in_other_charge_state(
            document, site, MUONIUM_CHARGE_STATE, energy=-12.5
        )

        candidates = eligible_quantum_source_candidates(document)

        by_state = {charge_state_for_job(candidate.job): candidate for candidate in candidates}
        assert set(by_state) == {POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE}
        linked, muonium = by_state[POSITIVE_MUON_CHARGE_STATE], by_state[MUONIUM_CHARGE_STATE]
        # The site's own link keeps the bare site id as its key.
        assert linked.key == str(site.id)
        assert muonium.key == f"{site.id}:muonium"
        assert muonium.job is muonium_job
        assert (linked.total_energy_eV, muonium.total_energy_eV) == (-10.0, -12.5)
        assert quantum_source_key(document, site, muonium_job) == muonium.key
        assert quantum_source_labels_by_key(candidates) == {
            linked.key: "O1",
            muonium.key: "O1_muonium",
        }
        assert quantum_seed_name_for_key(document, None, muonium.key) == "quantum_O1_muonium"
        stored = serialize_quantum_sources(document, [muonium.key, site.id, muonium.key])
        assert [(entry["key"], entry["charge_state"]) for entry in stored] == [
            (muonium.key, MUONIUM_CHARGE_STATE),
            (str(site.id), POSITIVE_MUON_CHARGE_STATE),
        ]
        assert site_charge_state_relaxation_jobs(document) == {
            site.id: {MUONIUM_CHARGE_STATE: muonium_job}
        }

    def test_the_other_charge_state_needs_a_completed_relaxation(
        self, document: ProjectDocument
    ) -> None:
        site = _add_relaxed_source(document, "O1", energy=-10.0)
        muonium_job = _relax_in_other_charge_state(
            document, site, MUONIUM_CHARGE_STATE, energy=-12.5
        )

        muonium_job.status = JobStatus.ACTIVE
        muonium_job.activity = JobActivity.RUNNING
        assert [candidate.key for candidate in eligible_quantum_source_candidates(document)] == [
            str(site.id)
        ]

        muonium_job.status = JobStatus.COMPLETED
        for run in [run for run in document.runs.values() if run.job_id == muonium_job.id]:
            del document.runs[run.id]
        assert [candidate.key for candidate in eligible_quantum_source_candidates(document)] == [
            str(site.id)
        ]

    def test_the_other_charge_state_stays_a_source_when_the_site_link_is_cleared(
        self,
        document: ProjectDocument,
    ) -> None:
        site = _add_relaxed_source(document, "O1", energy=-10.0)
        _relax_in_other_charge_state(document, site, MUONIUM_CHARGE_STATE, energy=-12.5)

        site.clear_relaxation()

        candidates = eligible_quantum_source_candidates(document)
        assert [
            (candidate.key, charge_state_for_job(candidate.job)) for candidate in candidates
        ] == [(f"{site.id}:muonium", MUONIUM_CHARGE_STATE)]

    def test_paths_between_two_sites_are_kept_apart_per_charge_state(
        self, document: ProjectDocument
    ) -> None:
        first = _add_relaxed_source(document, "A", energy=-10.0, muon=(0.25, 0.25, 0.25))
        second = _add_relaxed_source(document, "B", energy=-9.0, muon=(0.75, 0.25, 0.25))
        _relax_in_other_charge_state(
            document, first, MUONIUM_CHARGE_STATE, energy=-12.0, muon=(0.25, 0.25, 0.25)
        )
        _relax_in_other_charge_state(
            document, second, MUONIUM_CHARGE_STATE, energy=-11.0, muon=(0.75, 0.25, 0.25)
        )

        positive = enumerate_energy_barrier_source_candidates(
            document, str(first.id), str(second.id)
        )
        muonium = enumerate_energy_barrier_source_candidates(
            document, f"{first.id}:muonium", f"{second.id}:muonium"
        )

        assert positive and muonium
        assert positive[0].key == f"{first.id}:{second.id}:1"
        assert muonium[0].key == f"{first.id}:muonium:{second.id}:muonium:1"
        assert energy_barrier_source_label(muonium[0]) == "A_muonium_to_B_muonium_path1"
        # Stored paths rebuild their endpoints under the same keys.
        document.ui_state["energy_barriers_form"] = {
            "generated_sources": serialize_energy_barrier_source_candidates([*positive, *muonium])
        }
        rebuilt = {
            candidate.key: candidate
            for candidate in eligible_energy_barrier_source_candidates(document)
        }
        assert rebuilt[muonium[0].key].reactant.key == f"{first.id}:muonium"
        assert rebuilt[muonium[0].key].reactant.total_energy_eV == -12.0
        assert rebuilt[positive[0].key].reactant.key == str(first.id)

    def test_the_bare_key_stays_with_its_charge_state_after_a_reset(
        self, document: ProjectDocument
    ) -> None:
        from mufinder.services.site_relaxations import record_site_relaxation

        site = _add_relaxed_source(document, "O1", energy=-10.0)
        linked_run = document.runs[site.relaxation_run_id]
        record_site_relaxation(
            document,
            site,
            linked_run,
            document.jobs[linked_run.job_id],
            total_energy_eV=-10.0,
            fractional_position=None,
        )
        muonium_job = _relax_in_other_charge_state(
            document, site, MUONIUM_CHARGE_STATE, energy=-12.5
        )

        site.clear_relaxation()
        muonium_run = latest_run_for_job(document, muonium_job.id)
        assert not record_site_relaxation(
            document,
            site,
            muonium_run,
            muonium_job,
            total_energy_eV=-12.5,
            fractional_position=None,
        )

        assert [candidate.key for candidate in eligible_quantum_source_candidates(document)] == [
            f"{site.id}:muonium"
        ]

    @pytest.mark.parametrize(
        (
            "second_output",
            "first_offset_s",
            "second_offset_s",
            "submitted_offsets",
            "second_state",
            "expected_labels",
        ),
        [
            pytest.param(
                "files/shared/seed.castep",
                0,
                0,
                (None, None),
                "completed",
                [],
                id="tied-created-at-shared-output",
            ),
            pytest.param(
                "files/shared/seed.castep",
                0,
                10,
                (20, 20),
                "completed",
                [],
                id="tied-submitted-at-shared-output",
            ),
            pytest.param(
                "files/shared/seed.castep",
                0,
                60,
                (None, None),
                "completed",
                ["site_b"],
                id="distinct-created-at-keeps-newest-owner",
            ),
            pytest.param(
                "files/shared/seed.castep",
                60,
                0,
                (10, 120),
                "completed",
                ["site_b"],
                id="distinct-submitted-at-keeps-newest-owner",
            ),
            pytest.param(
                "files/shared/seed.castep",
                0,
                60,
                (None, None),
                "failed",
                [],
                id="newer-owner-ineligible-excludes-older",
            ),
            pytest.param(
                "files/other/seed.castep",
                0,
                0,
                (None, None),
                "completed",
                ["site_a", "site_b"],
                id="independent-outputs-keep-both",
            ),
        ],
    )
    def test_eligible_quantum_sources_respect_conflicting_relaxation_outputs_after_reload(
        self,
        document: ProjectDocument,
        second_output: str,
        first_offset_s: int,
        second_offset_s: int,
        submitted_offsets: tuple[int | None, int | None],
        second_state: str,
        expected_labels: list[str],
    ) -> None:
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        site_a = _add_relaxed_source(document, "site_a", energy=-10.0)
        site_b = _add_relaxed_source(document, "site_b", energy=-9.5)
        job_a = document.jobs[relaxation_job_id(document, site_a)]
        job_b = document.jobs[relaxation_job_id(document, site_b)]
        _set_relaxation_output_claim(
            document,
            job_a,
            "files/shared/seed.castep",
            created_at=base + timedelta(seconds=first_offset_s),
            submitted_at=(
                None
                if submitted_offsets[0] is None
                else base + timedelta(seconds=submitted_offsets[0])
            ),
        )
        _set_relaxation_output_claim(
            document,
            job_b,
            second_output,
            created_at=base + timedelta(seconds=second_offset_s),
            submitted_at=(
                None
                if submitted_offsets[1] is None
                else base + timedelta(seconds=submitted_offsets[1])
            ),
        )
        set_job_state(job_b, second_state)

        service = ProjectService()
        service.save_project(document)
        reloaded = service.load_project(document.project_root)

        candidates = eligible_quantum_source_candidates(reloaded)
        assert [candidate.site.label for candidate in candidates] == expected_labels

    @pytest.mark.skipif(os.name == "nt", reason="Windows output claims on POSIX")
    @pytest.mark.parametrize(
        ("windows_first", "tied", "expected"),
        [(True, False, ["b"]), (False, False, ["b"]), (True, True, [])],
    )
    def test_moved_relaxation_and_native_retry_share_an_output_after_reload(
        self, document: ProjectDocument, windows_first: bool, tied: bool, expected: list[str]
    ) -> None:
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        folder = "files/muon_relaxation"
        output = f"{folder}/positivemuon/s1/s1.castep"
        (document.project_root / output).parent.mkdir(parents=True)
        (document.project_root / output).touch()
        for label in ("a", "b"):
            site = _add_relaxed_source(document, label, energy=-10.0)
            job = document.jobs[relaxation_job_id(document, site)]
            windows = (label == "a") == windows_first
            definition = _relaxation_definition(document, [{"label": label}])
            definition.parameters.update(
                output_directory=folder.replace("/", "\\") if windows else folder,
                job_ids_by_label={label: str(job.id)},
                job_seed_names_by_label={label: "s1"},
            )
            _set_relaxation_output_claim(
                document,
                job,
                output.replace("/", "\\") if windows else output,
                created_at=base if tied or label == "a" else base + timedelta(seconds=1),
            )
        service = ProjectService()
        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        assert [
            source.site.label for source in eligible_quantum_source_candidates(reloaded)
        ] == expected

    @pytest.mark.usefixtures("ownership_local_timezone")
    @pytest.mark.parametrize(
        ("submission_times", "winner"),
        [
            pytest.param(("12:00", "11:30+00:00"), "site_a", id="legacy-utc"),
            pytest.param(("13:00+01:00", "11:30+00:00"), "site_a", id="aware-offset"),
            pytest.param(("12:00", "13:00+01:00"), None, id="mixed-equivalent-instants"),
            pytest.param(("12:00+00:00", "13:00+01:00"), None, id="aware-equivalent-instants"),
            pytest.param((None, "11:30+00:00"), "site_a", id="unsubmitted-creation-fallback"),
        ],
    )
    def test_reloaded_job_ownership_and_quantum_sources_use_utc(
        self,
        document: ProjectDocument,
        submission_times: tuple[str | None, str],
        winner: str | None,
    ) -> None:
        folder = document.project_root / "files" / "shared"
        job_ids = {}
        for label, created, submitted in zip(
            ("site_a", "site_b"), ("12:00", "12:15"), submission_times, strict=True
        ):
            site = _add_relaxed_source(document, label, energy=-10.0)
            job = document.jobs[relaxation_job_id(document, site)]
            _set_relaxation_output_claim(
                document,
                job,
                "files/shared/seed.castep",
                created_at=datetime.fromisoformat(f"2026-01-01T{created}"),
            )
            payload = to_jsonable(job)
            if submitted is not None:
                payload["submitted_at"] = f"2026-01-01T{submitted}"
            document.jobs[job.id] = project_codec.job_from_dict(payload)
            job_ids[label] = job.id

        owner = None if winner is None else job_ids[winner]
        eligible = [] if winner is None else [winner]
        for reverse in (False, True):
            if reverse:
                document.jobs = dict(reversed(document.jobs.items()))
                document.runs = dict(reversed(document.runs.items()))
            candidates = eligible_quantum_source_candidates(document)
            assert [candidate.site.label for candidate in candidates] == eligible
            owners = folder_seed_owners(
                document.jobs.values(), lambda _job: folder, lambda _job: "seed"
            )
            assert owners == {(normalized_dir_key(folder), "seed"): owner}

    def test_conflicted_linked_relaxation_is_not_usurped_by_another_row_in_same_charge_state(
        self,
        document: ProjectDocument,
    ) -> None:
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        site = _add_relaxed_source(document, "O1", energy=-10.0)
        rival = _add_relaxed_source(document, "rival", energy=-9.0)
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, site)],
            "files/shared/pos.castep",
            created_at=base,
        )
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, rival)],
            "files/shared/pos.castep",
            created_at=base,
        )
        other_pos = _add_unbound_second_charge_job(
            document,
            "O1_pos_other",
            POSITIVE_MUON_CHARGE_STATE,
            energy=-10.5,
            output_file="files/unique/pos_other.castep",
            created_at=base + timedelta(seconds=30),
        )
        muonium = _add_unbound_second_charge_job(
            document,
            "O1_mu",
            MUONIUM_CHARGE_STATE,
            energy=-12.5,
            output_file="files/unique/mu.castep",
            created_at=base + timedelta(seconds=30),
        )
        host_id = document.project.host_structure_id
        assert host_id is not None
        service = ProjectService()
        service.register_muon_relaxation_definition(
            document,
            input_structure_id=host_id,
            parameters={
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": "O1_pos_other",
                        "initial_fractional_position": list(site.initial_fractional_position),
                        "charge_state": POSITIVE_MUON_CHARGE_STATE,
                    },
                    {
                        "site_id": str(site.id),
                        "label": "O1_mu",
                        "initial_fractional_position": list(site.initial_fractional_position),
                        "charge_state": MUONIUM_CHARGE_STATE,
                    },
                ]
            },
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={
                f"{muon_charge_state_prefix(POSITIVE_MUON_CHARGE_STATE)}:O1_pos_other": str(
                    other_pos.id
                ),
                f"{muon_charge_state_prefix(MUONIUM_CHARGE_STATE)}:O1_mu": str(muonium.id),
            },
        )
        service.save_project(document)
        reloaded = service.load_project(document.project_root)

        candidates = eligible_quantum_source_candidates(reloaded)
        assert [(candidate.key, candidate.job.id) for candidate in candidates] == [
            (f"{site.id}:muonium", muonium.id)
        ]

    def test_second_charge_state_conflicts_across_sites_keep_only_newest_owner(
        self,
        document: ProjectDocument,
    ) -> None:
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        site_a = _add_relaxed_source(document, "A", energy=-10.0)
        site_b = _add_relaxed_source(document, "B", energy=-9.5)
        site_c = _add_relaxed_source(document, "C", energy=-9.2)
        site_d = _add_relaxed_source(document, "D", energy=-9.1)
        site_e = _add_relaxed_source(document, "E", energy=-9.0)
        site_f = _add_relaxed_source(document, "F", energy=-8.9)
        site_g = _add_relaxed_source(document, "G", energy=-8.8)
        site_h = _add_relaxed_source(document, "H", energy=-8.7)
        for site, path, offset_s in (
            (site_a, "files/pos/a.castep", 0),
            (site_b, "files/pos/b.castep", 0),
            # Site C's linked job loses to Site D's newer second-charge-state row.
            (site_c, "files/shared/cross_1.castep", 0),
            (site_d, "files/pos/d.castep", 0),
            (site_e, "files/pos/e.castep", 0),
            # Site F's linked job beats Site E's older second-charge-state row.
            (site_f, "files/shared/cross_2.castep", 60),
            (site_g, "files/pos/g.castep", 0),
            (site_h, "files/pos/h.castep", 0),
        ):
            _set_relaxation_output_claim(
                document,
                document.jobs[relaxation_job_id(document, site)],
                path,
                created_at=base + timedelta(seconds=offset_s),
            )

        # Distinct sites competing on second-charge-state rows: B (newer) beats A (older).
        mu_a_old = _add_unbound_second_charge_job(
            document,
            "A_mu",
            MUONIUM_CHARGE_STATE,
            energy=-11.0,
            output_file="files/shared/mu_ab.castep",
            created_at=base,
        )
        mu_b_new = _add_unbound_second_charge_job(
            document,
            "B_mu",
            MUONIUM_CHARGE_STATE,
            energy=-12.5,
            output_file="files/shared/mu_ab.castep",
            created_at=base + timedelta(seconds=60),
        )
        # Cross-path: D's muonium row (newer) beats C's linked job (older).
        mu_d_new = _add_unbound_second_charge_job(
            document,
            "D_mu",
            MUONIUM_CHARGE_STATE,
            energy=-12.2,
            output_file="files/shared/cross_1.castep",
            created_at=base + timedelta(seconds=60),
        )
        # Cross-path: E's muonium row (older) loses to F's linked job (newer).
        mu_e_old = _add_unbound_second_charge_job(
            document,
            "E_mu",
            MUONIUM_CHARGE_STATE,
            energy=-12.1,
            output_file="files/shared/cross_2.castep",
            created_at=base,
        )
        # Tied timestamps across G and H muonium rows: both excluded.
        mu_g_tied = _add_unbound_second_charge_job(
            document,
            "G_mu",
            MUONIUM_CHARGE_STATE,
            energy=-12.0,
            output_file="files/shared/mu_gh.castep",
            created_at=base,
        )
        mu_h_tied = _add_unbound_second_charge_job(
            document,
            "H_mu",
            MUONIUM_CHARGE_STATE,
            energy=-11.5,
            output_file="files/shared/mu_gh.castep",
            created_at=base,
        )

        host_id = document.project.host_structure_id
        assert host_id is not None
        mu_prefix = muon_charge_state_prefix(MUONIUM_CHARGE_STATE)
        service = ProjectService()
        row_specs = [
            (site_a, "A_mu", mu_a_old),
            (site_b, "B_mu", mu_b_new),
            (site_d, "D_mu", mu_d_new),
            (site_e, "E_mu", mu_e_old),
            (site_g, "G_mu", mu_g_tied),
            (site_h, "H_mu", mu_h_tied),
        ]
        service.register_muon_relaxation_definition(
            document,
            input_structure_id=host_id,
            parameters={
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": label,
                        "initial_fractional_position": list(site.initial_fractional_position),
                        "charge_state": MUONIUM_CHARGE_STATE,
                    }
                    for site, label, _job in row_specs
                ]
            },
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={
                f"{mu_prefix}:{label}": str(job.id) for _site, label, job in row_specs
            },
        )
        service.save_project(document)
        reloaded = service.load_project(document.project_root)

        candidates = eligible_quantum_source_candidates(reloaded)
        by_key = {candidate.key: candidate for candidate in candidates}
        assert set(by_key) == {
            str(site_a.id),
            str(site_b.id),
            str(site_d.id),
            str(site_e.id),
            str(site_f.id),
            str(site_g.id),
            str(site_h.id),
            f"{site_b.id}:muonium",
            f"{site_d.id}:muonium",
        }
        assert by_key[f"{site_b.id}:muonium"].job.id == mu_b_new.id
        assert by_key[f"{site_b.id}:muonium"].total_energy_eV == -12.5
        assert by_key[f"{site_d.id}:muonium"].job.id == mu_d_new.id
        assert by_key[f"{site_d.id}:muonium"].total_energy_eV == -12.2

    def test_duplicate_second_charge_state_row_does_not_hijack_conflicted_source_key(
        self,
        document: ProjectDocument,
    ) -> None:
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        site_a = _add_relaxed_source(document, "A", energy=-10.0)
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, site_a)],
            "files/pos/a.castep",
            created_at=base,
        )

        # First muonium row for site A owns f"{site_a.id}:muonium"; a newer duplicate row
        # sharing its .castep output must not silently hijack that key.
        mu_a_old = _add_unbound_second_charge_job(
            document,
            "A_mu_old",
            MUONIUM_CHARGE_STATE,
            energy=-11.0,
            output_file="files/shared/mu_a.castep",
            created_at=base,
        )
        mu_a_new = _add_unbound_second_charge_job(
            document,
            "A_mu_new",
            MUONIUM_CHARGE_STATE,
            energy=-12.5,
            output_file="files/shared/mu_a.castep",
            created_at=base + timedelta(seconds=60),
        )

        host_id = document.project.host_structure_id
        assert host_id is not None
        mu_prefix = muon_charge_state_prefix(MUONIUM_CHARGE_STATE)
        service = ProjectService()
        service.register_muon_relaxation_definition(
            document,
            input_structure_id=host_id,
            parameters={
                "rows": [
                    {
                        "site_id": str(site_a.id),
                        "label": "A_mu_old",
                        "initial_fractional_position": list(site_a.initial_fractional_position),
                        "charge_state": MUONIUM_CHARGE_STATE,
                    },
                    {
                        "site_id": str(site_a.id),
                        "label": "A_mu_new",
                        "initial_fractional_position": list(site_a.initial_fractional_position),
                        "charge_state": MUONIUM_CHARGE_STATE,
                    },
                ]
            },
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={
                f"{mu_prefix}:A_mu_old": str(mu_a_old.id),
                f"{mu_prefix}:A_mu_new": str(mu_a_new.id),
            },
        )
        service.save_project(document)
        reloaded = service.load_project(document.project_root)

        assert (
            site_charge_state_relaxation_jobs(reloaded)[site_a.id][MUONIUM_CHARGE_STATE].id
            == mu_a_old.id
        )
        assert [candidate.key for candidate in eligible_quantum_source_candidates(reloaded)] == [
            str(site_a.id)
        ]

    @pytest.mark.parametrize("rival_offset_s", [0, 60], ids=["tied-rival", "newer-rival"])
    def test_pinned_source_selection_marks_conflicted_representative_unresolved(
        self, document: ProjectDocument, rival_offset_s: int
    ) -> None:
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        host = _host(document)
        low = _add_relaxed_source(document, "low", energy=-10.0)
        high = _add_relaxed_source(document, "high", energy=-9.5)
        low_job_id = relaxation_job_id(document, low)
        high_job_id = relaxation_job_id(document, high)
        _set_relaxation_output_claim(
            document, document.jobs[low_job_id], "files/shared/low.castep", created_at=base
        )
        _set_relaxation_output_claim(
            document, document.jobs[high_job_id], "files/unique/high.castep", created_at=base
        )
        workspace = clustered_workspace(
            host,
            [
                ClusterSpec(1, low_job_id, (0.25, 0.25, 0.25), 0.0, "8c"),
                ClusterSpec(2, high_job_id, (0.5, 0.0, 0.0), 0.5, "4b"),
            ],
        )
        pin_workspace(document, workspace)
        initial = pinned_source_selection(document)
        assert initial.keys() == [str(low.id), str(high.id)]
        assert initial.unresolved == ()

        rival = _add_relaxed_source(document, "rival", energy=-9.8)
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, rival)],
            "files/shared/low.castep",
            created_at=base + timedelta(seconds=rival_offset_s),
        )
        service = ProjectService()
        service.save_project(document)
        reloaded = service.load_project(document.project_root)

        selection = pinned_source_selection(reloaded)
        assert selection.keys() == [str(high.id)]
        assert [
            (site.cluster_index, site.representative_job_id) for site in selection.unresolved
        ] == [(1, low_job_id)]

    def test_eligible_quantum_sources_checks_conflicts_and_latest_runs_once_per_call(
        self, document: ProjectDocument, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.services import job_paths as job_paths_module
        from mufinder.services import job_results as job_results_module
        from mufinder.services import source_candidates as source_candidates_module

        conflict_calls = 0
        latest_run_calls = 0
        total_energy_calls = 0
        original_conflicts = job_paths_module.conflicting_relaxation_outputs
        original_latest_runs = job_results_module.latest_runs_by_job
        original_total_energy = job_results_module.total_energy_for_job

        def counted_conflicts(doc, **kwargs):
            nonlocal conflict_calls
            conflict_calls += 1
            return original_conflicts(doc, **kwargs)

        def counted_latest_runs(doc):
            nonlocal latest_run_calls
            latest_run_calls += 1
            return original_latest_runs(doc)

        def counted_total_energy(doc, job_id):
            nonlocal total_energy_calls
            total_energy_calls += 1
            return original_total_energy(doc, job_id)

        monkeypatch.setattr(
            source_candidates_module, "conflicting_relaxation_outputs", counted_conflicts
        )
        monkeypatch.setattr(source_candidates_module, "latest_runs_by_job", counted_latest_runs)
        monkeypatch.setattr(job_paths_module, "latest_runs_by_job", counted_latest_runs)
        monkeypatch.setattr(source_candidates_module, "total_energy_for_job", counted_total_energy)

        # Empty sites short-circuits before indexing runs or conflicts, even with runs present.
        orphan_job = Job(
            label="orphan-relax",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE),
            status=JobStatus.COMPLETED,
        )
        orphan_run = CalculationRun(job_id=orphan_job.id, status=JobStatus.COMPLETED)
        document.jobs[orphan_job.id] = orphan_job
        document.runs[orphan_run.id] = orphan_run
        assert eligible_quantum_source_candidates(document) == []
        assert (conflict_calls, latest_run_calls, total_energy_calls) == (0, 0, 0)
        assert (
            source_candidates_module.eligible_phonon_source_candidates(
                document, include_unrelaxed_transition_states=True
            )
            == []
        )
        assert (conflict_calls, latest_run_calls, total_energy_calls) == (0, 0, 0)

        # Multiple sites across linked and second-charge-state paths index once.
        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        site_a = _add_relaxed_source(document, "A", energy=-10.0)
        site_b = _add_relaxed_source(document, "B", energy=-9.5)
        site_c = _add_relaxed_source(document, "C", energy=-9.0)
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, site_a)],
            "files/shared/ab.castep",
            created_at=base,
        )
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, site_b)],
            "files/shared/ab.castep",
            created_at=base,
        )
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, site_c)],
            "files/unique/c.castep",
            created_at=base,
        )
        mu_c = _relax_in_other_charge_state(document, site_c, MUONIUM_CHARGE_STATE, energy=-12.0)
        _set_relaxation_output_claim(document, mu_c, "files/unique/c_mu.castep", created_at=base)

        candidates = eligible_quantum_source_candidates(document)
        assert {candidate.key for candidate in candidates} == {
            str(site_c.id),
            f"{site_c.id}:muonium",
        }
        assert (conflict_calls, latest_run_calls, total_energy_calls) == (1, 1, 0)

        phonon_candidates = source_candidates_module.eligible_phonon_source_candidates(
            document, include_unrelaxed_transition_states=True
        )
        assert {candidate.key for candidate in phonon_candidates} == {
            str(site_c.id),
            f"{site_c.id}:muonium",
        }
        assert (conflict_calls, latest_run_calls, total_energy_calls) == (2, 2, 0)

    def test_eligible_phonon_sources_do_not_fall_back_to_unrelaxed_for_conflicted_transition_states(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import set_site_kind_for_charge
        from mufinder.services.source_candidates import (
            QuantumSourceCandidate,
            UnrelaxedTransitionStateSource,
            eligible_phonon_source_candidates,
        )

        base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        host = _host(document)

        # (a) Reclassified 2x2x2 supercell saddle on site.relaxation_run_id whose output conflicts,
        #     while muonium on the same site remains an unrelated unrelaxed transition state.
        ts_linked = _add_relaxed_source(
            document,
            "ts_linked",
            energy=-811.2,
            muon=(0.125, 0.0, 0.0),
            extra_species=("Si",) * 14,
        )
        ts_linked.source_structure_id = host.id
        ts_linked.initial_fractional_position = [0.13, 0.41, 0.27]
        ts_linked.relaxed_fractional_position = [0.25, 0.0, 0.0]
        ts_linked_run = document.runs[ts_linked.relaxation_run_id]
        assert ts_linked_run.result_id is not None
        ts_linked_struct = document.structures[
            document.results[ts_linked_run.result_id].derived_structure_ids[0]
        ]
        ts_linked_struct.lattice_vectors = [
            [2.0 * value for value in vector] for vector in host.lattice_vectors
        ]
        set_site_kind_for_charge(ts_linked, POSITIVE_MUON_CHARGE_STATE, "transition_state")
        set_site_kind_for_charge(ts_linked, MUONIUM_CHARGE_STATE, "transition_state")
        ts_linked_rival = _add_relaxed_source(document, "ts_linked_rival", energy=-811.0)
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, ts_linked)],
            "files/shared/ts_linked.castep",
            created_at=base,
        )
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, ts_linked_rival)],
            "files/shared/ts_linked.castep",
            created_at=base,
        )

        # (b) Site with an independent positive-muon relaxation and a conflicted muonium
        #     second-charge-state transition-state relaxation.
        ts_second = _add_relaxed_source(document, "ts_second", energy=-10.0)
        ts_second.source_structure_id = host.id
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, ts_second)],
            "files/unique/ts_second_pos.castep",
            created_at=base,
        )
        set_site_kind_for_charge(ts_second, MUONIUM_CHARGE_STATE, "transition_state")
        ts_second_mu = _relax_in_other_charge_state(
            document, ts_second, MUONIUM_CHARGE_STATE, energy=-12.0
        )
        ts_second_mu_rival = _add_relaxed_source(
            document, "ts_second_mu_rival", energy=-11.8, charge_state=MUONIUM_CHARGE_STATE
        )
        _set_relaxation_output_claim(
            document, ts_second_mu, "files/shared/ts_second_mu.castep", created_at=base
        )
        _set_relaxation_output_claim(
            document,
            document.jobs[relaxation_job_id(document, ts_second_mu_rival)],
            "files/shared/ts_second_mu.castep",
            created_at=base,
        )

        service = ProjectService()
        service.save_project(document)
        reloaded = service.load_project(document.project_root)

        phonon_candidates = eligible_phonon_source_candidates(
            reloaded, include_unrelaxed_transition_states=True
        )
        by_key = {candidate.key: candidate for candidate in phonon_candidates}
        # Neither conflicted transition-state charge may leak as an UnrelaxedTransitionStateSource.
        assert str(ts_linked.id) not in by_key
        assert f"{ts_second.id}:muonium" not in by_key
        # Unrelated unrelaxed charge on ts_linked and clean positive-muon on ts_second stay eligible.
        assert isinstance(by_key[f"{ts_linked.id}:muonium"], UnrelaxedTransitionStateSource)
        assert isinstance(by_key[str(ts_second.id)], QuantumSourceCandidate)


def _attach_relaxation_definition_row(
    document: ProjectDocument,
    site: MuonSite,
    job: Job,
    *,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    supercell_matrix: list[list[int]] | None = None,
    parameter_values: dict[str, object] | None = None,
) -> CalculationDefinition:
    from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE

    definition = next(
        (
            item
            for item in document.calculations.values()
            if item.workflow_stage == WorkflowStage.MUON_RELAXATION
            and item.calc_type == MUON_RELAXATION_DEFINITION_CALC_TYPE
        ),
        None,
    )
    if definition is None:
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
            parameters={
                "configuration": {"rows": []},
                "job_ids_by_label": {},
            },
            input_structure_ids=(
                [document.project.host_structure_id]
                if document.project.host_structure_id is not None
                else []
            ),
        )
        document.calculations[definition.id] = definition
    row_key = f"{muon_charge_state_prefix(charge_state)}:{site.label}"
    definition.parameters["job_ids_by_label"][row_key] = str(job.id)
    definition.parameters["configuration"]["rows"].append(
        {
            "label": site.label,
            "charge_state": charge_state,
            "site_id": str(site.id),
            "supercell_matrix": supercell_matrix,
            "parameter_values": dict(parameter_values or {}),
        }
    )
    return definition


def _attach_phonon_result_for_candidate(
    document: ProjectDocument,
    candidate_key: str,
    data: dict[str, object],
    *,
    recorded_run_id: str | None = None,
    recorded_fingerprint: str | None = None,
) -> Job:
    from mufinder.services.source_candidates import (
        PHONON_JOB_MAPPING,
        PHONON_SOURCE_FINGERPRINT_MAPPING,
        PHONON_SOURCE_RUN_MAPPING,
    )
    from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

    definition = next(
        (
            item
            for item in document.calculations.values()
            if item.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
            and item.calc_type == QUANTUM_PHONON_SET_CALC_TYPE
        ),
        None,
    )
    if definition is None:
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={
                PHONON_JOB_MAPPING: {},
                PHONON_SOURCE_RUN_MAPPING: {},
                PHONON_SOURCE_FINGERPRINT_MAPPING: {},
            },
        )
        document.calculations[definition.id] = definition
    job = Job(
        label=f"phonon_{candidate_key[:8]}",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
        status=JobStatus.COMPLETED,
    )
    document.jobs[job.id] = job
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=QUANTUM_PHONON_CALC_TYPE,
        data=dict(data),
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    definition.parameters.setdefault(PHONON_JOB_MAPPING, {})[candidate_key] = str(job.id)
    if recorded_run_id is not None:
        definition.parameters.setdefault(PHONON_SOURCE_RUN_MAPPING, {})[candidate_key] = (
            recorded_run_id
        )
    if recorded_fingerprint is not None:
        definition.parameters.setdefault(PHONON_SOURCE_FINGERPRINT_MAPPING, {})[candidate_key] = (
            recorded_fingerprint
        )
    return job


class TestSourceCandidatesSeedsOrphansAndBarrierValidation:
    def test_removing_a_chosen_source_drops_the_inputs_only_it_used(self) -> None:
        """A removed site's host structure goes even while another chosen site is stale."""

        kept_site, stale_site, gone_site = uuid4(), uuid4(), uuid4()
        kept_structure, gone_structure = uuid4(), uuid4()

        def entry(site: UUID, structure: UUID) -> dict[str, object]:
            return {"key": str(site), "site_id": str(site), "relaxed_structure_id": str(structure)}

        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type="hyperfine",
            parameters={
                "configuration": {
                    "sources": [
                        entry(kept_site, kept_structure),
                        entry(stale_site, kept_structure),
                        entry(gone_site, gone_structure),
                    ],
                    "selected_sources": [str(kept_site), str(stale_site), str(gone_site)],
                }
            },
            input_structure_ids=[kept_structure, gone_structure],
            input_site_ids=[kept_site, stale_site, gone_site],
        )

        remove_selected_sources(definition, [str(gone_site)], kept=[str(kept_site)])

        config = definition.parameters["configuration"]
        assert config["selected_sources"] == [str(kept_site), str(stale_site)]
        assert [source["key"] for source in config["sources"]] == [str(kept_site), str(stale_site)]
        assert definition.input_site_ids == [kept_site, stale_site]
        assert definition.input_structure_ids == [kept_structure]

    def test_removing_a_source_keeps_a_structure_a_row_without_an_entry_may_need(self) -> None:
        kept_site, gone_site, structure = uuid4(), uuid4(), uuid4()
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="quantum",
            parameters={
                "configuration": {
                    "sources": [
                        {
                            "key": str(gone_site),
                            "site_id": str(gone_site),
                            "relaxed_structure_id": str(structure),
                        }
                    ],
                    "selected_sources": [str(gone_site)],
                }
            },
            input_structure_ids=[structure],
            input_site_ids=[kept_site, gone_site],
        )

        # A row with a job whose stored entry predates structure ids.
        remove_selected_sources(definition, [str(gone_site)], kept=[str(kept_site)])

        assert definition.input_site_ids == [kept_site]
        assert definition.input_structure_ids == [structure]

    def test_quantum_seed_name_for_key_bounds_overlong_and_muonium_labels_without_collisions(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, validate_job_folder_name

        shared_prefix = "imported_" + "a" * 111  # 120 characters
        first = _add_relaxed_source(document, f"{shared_prefix}_alpha", energy=-10.0)
        second = _add_relaxed_source(document, f"{shared_prefix}_beta", energy=-9.0)
        duplicate = _add_relaxed_source(document, f"{shared_prefix}_alpha", energy=-8.0)
        _relax_in_other_charge_state(document, first, MUONIUM_CHARGE_STATE, energy=-12.0)
        muonium_key = f"{first.id}:muonium"

        seeds = {
            "first": quantum_seed_name_for_key(document, None, str(first.id)),
            "second": quantum_seed_name_for_key(document, None, str(second.id)),
            "duplicate": quantum_seed_name_for_key(document, None, str(duplicate.id)),
            "muonium": quantum_seed_name_for_key(document, None, muonium_key),
        }

        for seed in seeds.values():
            assert len(seed) <= MAX_JOB_NAME_LENGTH
            assert seed.startswith("quantum_")
            validate_job_folder_name(seed)
        assert len(set(seeds.values())) == len(seeds)
        # Deterministic on repeated reads.
        assert quantum_seed_name_for_key(document, None, str(first.id)) == seeds["first"]
        assert quantum_seed_name_for_key(document, None, muonium_key) == seeds["muonium"]

        # Ordinary labels whose quantum_<label> fits within 128 chars remain unchanged.
        short = _add_relaxed_source(document, "O1", energy=-7.0)
        assert quantum_seed_name_for_key(document, None, str(short.id)) == "quantum_O1"

    def test_quantum_seed_name_for_key_preserves_unrecorded_legacy_bound_jobs(
        self,
        document: ProjectDocument,
    ) -> None:
        label = "s" * 121
        site = _add_relaxed_source(document, label, energy=-10.0)
        key = str(site.id)
        legacy_seed = f"quantum_{label}"

        # An existing legacy singlepoint or pre-seed-map phonon job with no saved seed
        # keeps its inferred uncompacted directory name so existing files stay reachable.
        for mapping_name in ("singlepoint_job_ids_by_label", "phonon_job_ids_by_label"):
            definition = CalculationDefinition(
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                calc_type="castep_quantum_phonon_set",
                parameters={mapping_name: {key: str(uuid4())}},
            )
            assert quantum_seed_name_for_key(document, definition, key) == legacy_seed

        # A new unbound row compacts to <= 128 characters.
        empty_definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon_set",
            parameters={},
        )
        compacted = quantum_seed_name_for_key(document, empty_definition, key)
        assert compacted != legacy_seed
        assert len(compacted) == 128

    def test_result_row_key_and_bidirectional_run_lookup(self, document: ProjectDocument) -> None:
        job = Job(
            label="magres_1",
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type="castep_hyperfine",
            status=JobStatus.COMPLETED,
        )
        document.jobs[job.id] = job
        direct_run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        direct_result = Result(
            calculation_run_id=direct_run.id,
            result_type="castep_hyperfine",
            created_at=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
            data={"isotropic_mhz": -10.0},
        )
        reverse_result = Result(
            calculation_run_id=None,
            result_type="castep_hyperfine",
            created_at=datetime(2026, 1, 1, 11, 0, 0, tzinfo=timezone.utc),
            data={"isotropic_mhz": -20.0},
        )
        reverse_run = CalculationRun(
            job_id=job.id, result_id=reverse_result.id, status=JobStatus.COMPLETED
        )
        standalone = Result(
            calculation_run_id=None,
            result_type="castep_hyperfine",
            data={"isotropic_mhz": -30.0},
        )
        other_type = Result(
            calculation_run_id=direct_run.id,
            result_type="castep_quantum_phonon",
            data={"muon_zpe_total_eV": 0.5},
        )
        document.runs[direct_run.id] = direct_run
        document.runs[reverse_run.id] = reverse_run
        for res in (direct_result, reverse_result, standalone, other_type):
            document.results[res.id] = res

        assert result_row_key(direct_result.id) == f"{RESULT_ROW_PREFIX}{direct_result.id}"
        assert run_for_result(document, direct_result) is direct_run
        assert run_for_result(document, reverse_result) is reverse_run
        assert run_for_result(document, standalone) is None
        assert run_for_result(None, direct_result) is None

        by_job, standalone_list = newest_results_for_calc_type(document, "castep_hyperfine")
        assert by_job == {job.id: reverse_result}
        assert standalone_list == [standalone]
        assert newest_results_for_calc_type(None, "castep_hyperfine") == ({}, [])

    def test_orphan_result_labels_support_result_data_and_definition_sources(
        self,
        document: ProjectDocument,
    ) -> None:
        site = add_relaxed_muon_site(
            document,
            label="O1",
            charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE,
            total_energy=-5.0,
        )
        site_key = str(site.id)
        relax_job_id = relaxation_job_id(document, site)
        phonon_job = Job(
            label="quantum_phonon_O1",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon",
            status=JobStatus.COMPLETED,
        )
        document.jobs[phonon_job.id] = phonon_job
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon_set",
            parameters={
                "configuration": {
                    "sources": [
                        {
                            "key": site_key,
                            "site_id": str(site.id),
                            "source_relaxation_job_id": str(relax_job_id),
                            "label": "Stored O1",
                            "charge_state": MUONIUM_CHARGE_STATE,
                        }
                    ]
                }
            },
        )

        # Without bound_def (Hyperfine fallback order): falls back to job.label / fallback when
        # result.data carries no source fields and no StoppingSite record exists.
        phonon_result = Result(result_type="castep_quantum_phonon", data={"muon_zpe_total_eV": 0.4})
        assert (
            orphan_result_site_label(
                document,
                phonon_result,
                phonon_job,
                {},
                bound_key=site_key,
                fallback="Hyperfine",
            )
            == "quantum_phonon_O1"
        )
        assert orphan_result_charge_label(document, phonon_result, fallback="–") == "–"

        # With bound_def (Quantum Corrections provenance lookup): resolves site and charge from
        # the owning definition's configuration["sources"].
        assert (
            orphan_result_site_label(
                document,
                phonon_result,
                phonon_job,
                {},
                bound_def=definition,
                bound_key=site_key,
                fallback="Quantum phonon",
            )
            == "O1"
        )
        assert (
            orphan_result_charge_label(
                document,
                phonon_result,
                bound_def=definition,
                bound_key=site_key,
                fallback="–",
            )
            == "muonium"
        )

        # When the site entity itself is gone, configuration["sources"] still supplies its stored label.
        document.sites.pop(site.id)
        assert (
            orphan_result_site_label(
                document,
                phonon_result,
                phonon_job,
                {},
                bound_def=definition,
                bound_key=site_key,
                fallback="Quantum phonon",
            )
            == "Stored O1"
        )

        # StoppingSite record overrides stored source label when present.
        record = StoppingSite(
            name="Preferred site",
            source_key=site_key,
            charge_state=POSITIVE_MUON_CHARGE_STATE,
        )
        assert (
            orphan_result_site_label(
                document,
                phonon_result,
                phonon_job,
                {},
                records={site_key: record},
                bound_def=definition,
                bound_key=site_key,
                fallback="Quantum phonon",
            )
            == "Preferred site"
        )

        # Standalone result with no provenance falls back cleanly.
        bare_result = Result(result_type="castep_hyperfine", data={})
        assert (
            orphan_result_site_label(document, bare_result, None, {}, fallback="Hyperfine")
            == "Hyperfine"
        )
        assert orphan_result_charge_label(document, bare_result, fallback="–") == "–"

    def test_newest_results_for_calc_type_compares_naive_and_aware_timestamps_as_utc(
        self,
        document: ProjectDocument,
    ) -> None:
        job = Job(
            label="quantum_1",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon",
            status=JobStatus.COMPLETED,
        )
        document.jobs[job.id] = job
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        document.runs[run.id] = run
        earlier_aware = Result(
            calculation_run_id=run.id,
            result_type="castep_quantum_phonon",
            created_at=datetime(2026, 1, 1, 11, 30, tzinfo=timezone.utc),
            data={"muon_zpe_total_eV": 0.4},
        )
        later_naive = Result(
            calculation_run_id=run.id,
            result_type="castep_quantum_phonon",
            created_at=datetime(2026, 1, 1, 12, 0),
            data={"muon_zpe_total_eV": 0.5},
        )
        document.results[earlier_aware.id] = earlier_aware
        document.results[later_naive.id] = later_naive

        by_job, standalone = newest_results_for_calc_type(
            document, "castep_quantum_phonon", require_mapping_data=True
        )
        assert by_job == {job.id: later_naive}
        assert standalone == []

    def test_eligible_quantum_sources_stay_relaxed_only_while_phonon_sources_opt_in_unrelaxed_ts(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            eligible_phonon_source_candidates,
            phonon_source_candidate_by_key,
        )
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            nudge_transition_state_off_ridge,
        )

        eq_site = _add_relaxed_source(document, "Eq1", energy=-100.0)
        ts_record = create_transition_state_site(document, (0.5, 0.25, 0.25), label="ts_unrelaxed")

        # Existing relaxed-only query remains strictly relaxed-only.
        relaxed_only = eligible_quantum_source_candidates(document)
        assert [cand.key for cand in relaxed_only] == [str(eq_site.id)]
        assert (
            eligible_phonon_source_candidates(document, include_unrelaxed_transition_states=False)
            == relaxed_only
        )

        # Opt-in phonon query includes UnrelaxedTransitionStateSource with deterministic fingerprint.
        phonon_sources = eligible_phonon_source_candidates(
            document, include_unrelaxed_transition_states=True
        )
        ts_source = next(item for item in phonon_sources if item.key == ts_record.source_key)
        assert isinstance(ts_source, UnrelaxedTransitionStateSource)
        assert ts_source.is_unrelaxed is True
        assert "H:mu" in ts_source.structure.species
        fp_initial = ts_source.geometry_fingerprint
        assert (
            phonon_source_candidate_by_key(document, ts_record.source_key).geometry_fingerprint
            == fp_initial
        )

        # Modifying coordinates invalidates geometry_fingerprint immediately.
        ts_site = document.sites[ts_record.representative_site_id]
        ts_site.initial_fractional_position = [0.5, 0.31, 0.25]
        fp_edited = phonon_source_candidate_by_key(
            document, ts_record.source_key
        ).geometry_fingerprint
        assert fp_edited != fp_initial

        # Nudging off a ridge in place also invalidates geometry_fingerprint.
        nudge_transition_state_off_ridge(
            document,
            ts_record.id,
            mode_vectors_cartesian=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            hop_tangent_cartesian=[1.0, 0.0, 0.0],
            step_ang=0.1,
            in_place=True,
        )
        fp_nudged = phonon_source_candidate_by_key(
            document, ts_record.source_key
        ).geometry_fingerprint
        assert fp_nudged != fp_edited

    def test_evaluate_path_barriers_reproduces_ito_et_al_table_iii_and_preserves_negative_delta_e(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.castep_io.types import ValueWithUnit
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.quantum_results import HessianVerdictKind
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            structure_geometry_fingerprint,
        )

        shared_params = {
            "cut_off_energy": ValueWithUnit(600.0, "eV"),
            "basis_precision": "FINE",
            "xc_functional": "PBE",
            "kpoint_mp_grid": [2, 2, 2],
            "spin_polarized": False,
        }
        site_is = _add_relaxed_source(document, "IS", energy=-1000.0000)
        site_fs = _add_relaxed_source(document, "FS", energy=-1000.0000)
        site_ts = _add_relaxed_source(document, "TS", energy=-999.5667)
        set_site_kind_for_charge(site_ts, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)

        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs, cand_ts = (
            by_key[str(site_is.id)],
            by_key[str(site_fs.id)],
            by_key[str(site_ts.id)],
        )
        for cand in (cand_is, cand_fs, cand_ts):
            _attach_relaxation_definition_row(
                document,
                cand.site,
                cand.job,
                supercell_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                parameter_values=shared_params,
            )

        # Ito et al., Phys. Rev. B 108, 224301 (2023), Table III:
        # Delta E_cl = 0.4333 eV, ZPE_TS = 0.5558 eV, ZPE_IS = 0.9375 eV -> Delta E_eff = 0.0516 eV.
        _attach_phonon_result_for_candidate(
            document,
            cand_is.key,
            {
                "muon_zpe_total_eV": 0.9375,
                "phonon_scope": "full_cell",
                "muon_zpe_modes": [
                    {"mode_index": 4, "frequency_cm": 4800.0},
                    {"mode_index": 5, "frequency_cm": 5000.0},
                    {"mode_index": 6, "frequency_cm": 5320.0},
                ],
            },
            recorded_run_id=str(cand_is.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_is.structure),
        )
        _attach_phonon_result_for_candidate(
            document,
            cand_fs.key,
            {"muon_zpe_total_eV": 0.9375, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_fs.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_fs.structure),
        )
        _attach_phonon_result_for_candidate(
            document,
            cand_ts.key,
            {
                "muon_zpe_total_eV": 0.5558,
                "phonon_scope": "full_cell",
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": -620.0},
                    {"mode_index": 5, "frequency_cm": 4300.0},
                    {"mode_index": 6, "frequency_cm": 4660.0},
                ],
                "phonon_mode_eigenvalues_cm": [-620.0, -0.3, 0.1, 0.2, 220.0, 4300.0, 4660.0],
            },
            recorded_run_id=str(cand_ts.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_ts.structure),
        )

        summary = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=cand_ts
        )
        assert summary.endpoints_comparable is True
        assert summary.direct_saddle is not None
        assert summary.direct_saddle.comparable is True
        assert summary.direct_saddle.classical_forward_eV == pytest.approx(0.4333)
        assert summary.direct_saddle.classical_reverse_eV == pytest.approx(0.4333)
        assert summary.direct_saddle.quantum_forward_eV == pytest.approx(0.0516)
        assert summary.direct_saddle.quantum_reverse_eV == pytest.approx(0.0516)
        assert summary.direct_saddle.zpe_exceeds_classical_forward is False
        assert summary.direct_saddle.mixed_zpe_scopes is False
        assert summary.direct_saddle.saddle_verdict is not None
        assert summary.direct_saddle.saddle_verdict.kind is HessianVerdictKind.FIRST_ORDER_SADDLE

        # Signed negative Delta E_eff = 0.2000 + 0.5558 - 0.9375 = -0.1817 eV is preserved, never clamped.
        from dataclasses import replace

        low_ts_cand = replace(cand_ts, total_energy_eV=-999.8000)
        neg_summary = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=low_ts_cand
        )
        assert neg_summary.direct_saddle is not None
        assert neg_summary.direct_saddle.quantum_forward_eV == pytest.approx(-0.1817)
        assert neg_summary.direct_saddle.quantum_reverse_eV == pytest.approx(-0.1817)
        assert neg_summary.direct_saddle.zpe_exceeds_classical_forward is True
        assert neg_summary.direct_saddle.zpe_exceeds_classical_reverse is True
        assert any(
            "without clamping" in note for note in neg_summary.direct_saddle.provenance_notes
        )

    @pytest.mark.parametrize(
        ("mismatch_name", "ts_override", "expected_fragment"),
        [
            ("cutoff", {"cut_off_energy": 650.0}, "cut_off_energy"),
            ("basis", {"basis_precision": "PRECISE"}, "basis_precision"),
            ("xc", {"xc_functional": "LDA"}, "xc_functional"),
            ("spin", {"spin_polarized": True}, "spin_polarized"),
            ("kgrid", {"kpoint_mp_grid": [3, 3, 3]}, "kpoint_mp_grid"),
        ],
    )
    def test_evaluate_path_barriers_refuses_mismatched_relaxation_parameters(
        self,
        document: ProjectDocument,
        mismatch_name: str,
        ts_override: dict[str, object],
        expected_fragment: str,
    ) -> None:
        from mufinder.services.source_candidates import evaluate_path_barriers

        base_params: dict[str, object] = {
            "cut_off_energy": 500.0,
            "basis_precision": "FINE",
            "xc_functional": "PBE",
            "kpoint_mp_grid": [2, 2, 2],
            "spin_polarized": False,
        }
        site_is = _add_relaxed_source(document, f"IS_{mismatch_name}", energy=-100.0)
        site_fs = _add_relaxed_source(document, f"FS_{mismatch_name}", energy=-100.0)
        site_ts = _add_relaxed_source(document, f"TS_{mismatch_name}", energy=-99.6)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs, cand_ts = (
            by_key[str(site_is.id)],
            by_key[str(site_fs.id)],
            by_key[str(site_ts.id)],
        )
        for cand in (cand_is, cand_fs):
            _attach_relaxation_definition_row(
                document, cand.site, cand.job, parameter_values=base_params
            )
        _attach_relaxation_definition_row(
            document, cand_ts.site, cand_ts.job, parameter_values={**base_params, **ts_override}
        )

        summary = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=cand_ts
        )
        assert summary.direct_saddle is not None
        assert summary.direct_saddle.comparable is False
        assert summary.direct_saddle.classical_forward_eV is None
        assert summary.direct_saddle.quantum_forward_eV is None
        assert any(
            expected_fragment in reason for reason in summary.direct_saddle.incomparability_reasons
        )

    @pytest.mark.parametrize(
        ("endpoint", "saddle", "comparable"),
        [
            # (stored spin_polarized, .param spin line, .cell SPIN= / None for no .cell,
            #  "imported" for an imported row)
            pytest.param((None, "", ""), (False, "SPIN_POLARIZED : FALSE", ""), True, id="off"),
            pytest.param(
                (None, "SPIN : 2", None), (True, "SPIN_POLARIZED : TRUE", ""), True, id="net-spin"
            ),
            pytest.param(
                (None, "", "SPIN= 1.0"),
                (True, "SPIN_POLARIZED : TRUE", "SPIN= 1.0"),
                True,
                id="atomic-spins",
            ),
            pytest.param(
                (None, "", ""), (True, "SPIN_POLARIZED : TRUE", ""), False, id="different"
            ),
            pytest.param(
                (None, "", "SPIN= 1.0"),
                (False, "SPIN_POLARIZED : FALSE", "SPIN= 1.0"),
                False,
                id="implied-on-against-off",
            ),
            pytest.param(
                (None, "", ""), (True, "SPIN_POLARIZED : FALSE", ""), False, id="contradicts-row"
            ),
            pytest.param(
                (None, "", None), (False, "SPIN_POLARIZED : FALSE", ""), False, id="no-cell"
            ),
            pytest.param(
                (None, None, ""), (False, "SPIN_POLARIZED : FALSE", ""), False, id="no-param"
            ),
            pytest.param(
                (None, "SPIN_POLARIZED : maybe", ""),
                (False, "SPIN_POLARIZED : FALSE", ""),
                False,
                id="unreadable-param",
            ),
            pytest.param(
                (None, "SPIN_POLARIZED=TRUE", ""),
                (False, "SPIN_POLARIZED : FALSE", ""),
                False,
                id="unsplit-param",
            ),
            pytest.param(
                (None, "", "SPIN = 1.0"),
                (False, "SPIN_POLARIZED : FALSE", ""),
                False,
                id="unread-atomic-spin",
            ),
            pytest.param(
                (None, "", "", "imported"),
                (False, "SPIN_POLARIZED : FALSE", ""),
                False,
                id="imported-cell-shows-no-spins",
            ),
            pytest.param(
                (None, "SPIN_POLARIZED : FALSE", "", "imported"),
                (False, "SPIN_POLARIZED : FALSE", ""),
                True,
                id="imported-param-settles",
            ),
        ],
    )
    def test_evaluate_path_barriers_compares_effective_spin_polarisation(
        self,
        document: ProjectDocument,
        endpoint: tuple,
        saddle: tuple,
        comparable: bool,
    ) -> None:
        from mufinder.services.source_candidates import evaluate_path_barriers

        folders: dict[UUID, str] = {}
        keys: list[str] = []
        for label, energy, (stored, param, spin, *origin) in (
            ("IS", -100.0, endpoint),
            ("FS", -100.0, endpoint),
            ("TS", -99.6, saddle),
        ):
            site = _add_relaxed_source(document, label, energy=energy)
            job = document.jobs[relaxation_job_id(document, site)]
            definition = _attach_relaxation_definition_row(
                document,
                site,
                job,
                parameter_values={
                    "cut_off_energy": 500.0,
                    **({} if stored is None else {"spin_polarized": stored}),
                },
            )
            definition.parameters["configuration"]["rows"][-1]["imported"] = bool(origin)
            folder = document.project_root / job.label
            folder.mkdir()
            if param is not None:
                (folder / f"{job.label}.param").write_text(
                    f"cut_off_energy : 500 eV\n{param}\n", encoding="utf-8"
                )
            if spin is not None:
                (folder / f"{job.label}.cell").write_text(
                    "%BLOCK LATTICE_CART\n5 0 0\n0 5 0\n0 0 5\n%ENDBLOCK LATTICE_CART\n"
                    f"%BLOCK POSITIONS_FRAC\nSi 0 0 0 {spin}\n%ENDBLOCK POSITIONS_FRAC\n",
                    encoding="utf-8",
                )
            folders[job.id] = job.label
            keys.append(str(site.id))

        def direct_saddle(doc: ProjectDocument):
            by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(doc)}
            reactant, product, transition = (by_key[key] for key in keys)
            summary = evaluate_path_barriers(
                doc,
                reactant=reactant,
                product=product,
                saddle=transition,
                output_directory=lambda job: (
                    doc.project_root / folders[job.id] if job.id in folders else None
                ),
            )
            assert summary.direct_saddle is not None
            return summary.direct_saddle

        service = ProjectService()
        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        for doc in (document, reloaded):
            direct = direct_saddle(doc)
            assert direct.comparable is comparable
            if comparable:
                assert direct.classical_forward_eV == pytest.approx(0.4)
                assert direct.classical_reverse_eV == pytest.approx(0.4)
            else:
                assert direct.classical_forward_eV is None
                assert any("spin_polarized" in text for text in direct.incomparability_reasons)

        if comparable:
            # A newer job in the same folder wrote those inputs, so they show nothing.
            owner = next(job for job in document.jobs.values() if job.label == "mu-IS")
            newer = replace(owner, id=uuid4(), created_at=owner.created_at + timedelta(days=1))
            document.jobs[newer.id] = newer
            folders[newer.id] = owner.label
            assert direct_saddle(document).comparable is False

    def test_evaluate_path_barriers_refuses_mismatched_charge_host_and_supercell(
        self,
        document: ProjectDocument,
    ) -> None:
        from dataclasses import replace

        from mufinder.services.source_candidates import evaluate_path_barriers

        site_is = _add_relaxed_source(document, "IS", energy=-100.0)
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0)
        site_ts_mu0 = add_relaxed_muon_site(
            document,
            label="TS_mu0",
            total_energy=-99.6,
            charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE,
        )
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs, cand_ts_mu0 = (
            by_key[str(site_is.id)],
            by_key[str(site_fs.id)],
            by_key[str(site_ts_mu0.id)],
        )

        charge_summary = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=cand_ts_mu0
        )
        assert charge_summary.direct_saddle is not None
        assert charge_summary.direct_saddle.comparable is False
        assert any(
            "charge" in reason.lower()
            for reason in charge_summary.direct_saddle.incomparability_reasons
        )

        # Different host structure on saddle is refused.
        other_host_struct = replace(cand_is.structure, parent_structure_id=uuid4())
        host_mismatch_ts = replace(cand_fs, structure=other_host_struct)
        host_summary = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=host_mismatch_ts
        )
        assert host_summary.direct_saddle is not None
        assert host_summary.direct_saddle.comparable is False
        assert any(
            "host" in reason.lower()
            for reason in host_summary.direct_saddle.incomparability_reasons
        )

        # Different supercell matrices (2x1x1 vs 1x2x1) with matching parameters are refused.
        site_ts_sc = _add_relaxed_source(document, "TS_sc", energy=-99.6)
        cand_ts_sc = next(
            cand
            for cand in eligible_quantum_source_candidates(document)
            if cand.key == str(site_ts_sc.id)
        )
        _attach_relaxation_definition_row(
            document, cand_is.site, cand_is.job, supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        _attach_relaxation_definition_row(
            document, cand_fs.site, cand_fs.job, supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        _attach_relaxation_definition_row(
            document,
            cand_ts_sc.site,
            cand_ts_sc.job,
            supercell_matrix=[[1, 0, 0], [0, 2, 0], [0, 0, 1]],
        )
        sc_summary = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=cand_ts_sc
        )
        assert sc_summary.direct_saddle is not None
        assert sc_summary.direct_saddle.comparable is False
        assert any(
            "supercell" in reason.lower()
            for reason in sc_summary.direct_saddle.incomparability_reasons
        )

    def test_evaluate_path_barriers_rejects_stale_zpes_and_separates_direct_saddle_from_neb_peak(
        self,
        document: ProjectDocument,
    ) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.quantum_results import HessianVerdictKind
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        host = document.structures[document.project.host_structure_id]
        lat = tuple(tuple(float(v) for v in row) for row in host.lattice_vectors)
        host_cart = tuple(
            tuple(float(v) for v in (np.asarray(pos) @ np.asarray(host.lattice_vectors)).tolist())
            for pos in host.fractional_positions
        )

        def _img(
            label: str, rc: float, energy: float, muon_frac: tuple[float, float, float]
        ) -> TransitionStateImage:
            mu_cart = tuple(
                float(v)
                for v in (np.asarray(muon_frac) @ np.asarray(host.lattice_vectors)).tolist()
            )
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=lat,
                species=(*host.species, "H:mu"),
                cartesian_positions=(*host_cart, mu_cart),
                forces=tuple((0.0, 0.0, 0.0) for _ in range(len(host.species) + 1)),
            )

        neb_images = [
            _img("REA", 0.0, -100.0, (0.25, 0.25, 0.25)),
            _img("TST", 0.25, -99.75, (0.37, 0.25, 0.25)),
            _img("TST", 0.50, -99.55, (0.50, 0.25, 0.25)),
            _img("TST", 0.75, -99.78, (0.63, 0.25, 0.25)),
            _img("PRO", 1.0, -100.0, (0.75, 0.25, 0.25)),
        ]
        neb_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={
                "barrier_height_eV": 0.45,
                "image_energies_eV": [img.energy for img in neb_images],
            },
        )
        document.results[neb_result.id] = neb_result

        site_is = _add_relaxed_source(document, "IS", energy=-100.0, muon=(0.25, 0.25, 0.25))
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0, muon=(0.75, 0.25, 0.25))
        for site in (site_is, site_fs):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs = by_key[str(site_is.id)], by_key[str(site_fs.id)]

        # Endpoint ZPEs in Full cell scope.
        _attach_phonon_result_for_candidate(
            document,
            cand_is.key,
            {"muon_zpe_total_eV": 0.90, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_is.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_is.structure),
        )
        _attach_phonon_result_for_candidate(
            document,
            cand_fs.key,
            {"muon_zpe_total_eV": 0.90, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_fs.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_fs.structure),
        )

        # Promote NEB peak -> unrelaxed TS with exact NEB peak geometry, run muon_only pre-screen.
        promoted_record = promote_neb_peak_to_transition_state(
            document, neb_result, images=neb_images, label="ts_neb_peak"
        )
        promoted_source = phonon_source_candidate_by_key(document, promoted_record.source_key)
        assert promoted_source is not None
        _attach_phonon_result_for_candidate(
            document,
            promoted_source.key,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": promoted_source.geometry_fingerprint,
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": -400.0},
                    {"mode_index": 2, "frequency_cm": 1700.0},
                    {"mode_index": 3, "frequency_cm": 1900.0},
                ],
            },
            recorded_fingerprint=promoted_source.geometry_fingerprint,
        )

        prescreen_summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=promoted_source,
            neb_result=neb_result,
            neb_images=neb_images,
        )
        assert prescreen_summary.geometries_differ is False
        assert prescreen_summary.direct_saddle is not None
        assert prescreen_summary.direct_saddle.comparable is False  # unrelaxed TS has no DFT energy
        assert prescreen_summary.neb_peak is not None
        assert prescreen_summary.neb_peak.comparable is True
        assert prescreen_summary.neb_peak.classical_forward_eV == pytest.approx(0.45)
        assert prescreen_summary.neb_peak.quantum_forward_eV == pytest.approx(0.45 + 0.55 - 0.90)
        assert prescreen_summary.neb_peak.uses_unrelaxed_saddle_zpe is True
        assert prescreen_summary.neb_peak.mixed_zpe_scopes is True
        assert any(
            "Mixed ZPE scope" in note for note in prescreen_summary.neb_peak.provenance_notes
        )
        assert any(
            "unrelaxed pre-screen" in note for note in prescreen_summary.neb_peak.provenance_notes
        )

        # The same Hessian at a converged NEB peak gives the same barrier, named for the peak.
        _attach_phonon_result_for_candidate(
            document,
            promoted_source.key,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_converged_neb_peak": True,
                "source_geometry_fingerprint": promoted_source.geometry_fingerprint,
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": -400.0},
                    {"mode_index": 2, "frequency_cm": 1700.0},
                    {"mode_index": 3, "frequency_cm": 1900.0},
                ],
            },
            recorded_fingerprint=promoted_source.geometry_fingerprint,
        )

        def _peak_barriers():
            return evaluate_path_barriers(
                document,
                reactant=cand_is,
                product=cand_fs,
                saddle=promoted_source,
                neb_result=neb_result,
                neb_images=neb_images,
            )

        peak_summary = _peak_barriers()
        assert peak_summary.neb_peak.quantum_forward_eV == pytest.approx(0.45 + 0.55 - 0.90)
        assert peak_summary.neb_peak.uses_unrelaxed_saddle_zpe is False
        assert "Transition-state ZPE comes from a Hessian at the converged NEB peak." in (
            peak_summary.neb_peak.provenance_notes
        )
        assert peak_summary.direct_saddle.comparable is False
        assert not any(
            "pre-screen" in note
            for barrier in (peak_summary.neb_peak, peak_summary.direct_saddle)
            for note in barrier.provenance_notes
        )
        peak_hessian = list(document.results.values())[-1]
        # A force over the tolerance makes either an unrelaxed pre-screen, whose ZPE is kept.
        peak_hessian.data["unconstrained_muon_force_eV_per_A"] = 0.5
        for converged_peak in (True, False):
            peak_hessian.data["source_converged_neb_peak"] = converged_peak
            forced = _peak_barriers().neb_peak
            assert forced.saddle_verdict.kind is HessianVerdictKind.UNRELAXED_ESTIMATE
            assert "non_stationary_force" in forced.saddle_verdict.flags
            assert forced.quantum_forward_eV == pytest.approx(0.45 + 0.55 - 0.90)
            assert forced.uses_unrelaxed_saddle_zpe is True
            assert any("unrelaxed pre-screen" in note for note in forced.provenance_notes)
        peak_hessian.data["source_converged_neb_peak"] = True
        del peak_hessian.data["unconstrained_muon_force_eV_per_A"]
        # Its mode count is checked as any saddle's is.
        peak_hessian.data["muon_zpe_modes"][1]["frequency_cm"] = -90.0
        assert _peak_barriers().neb_peak.quantum_forward_eV is None

        # Relaxed direct saddle at a DIFFERENT geometry keeps direct-saddle & NEB-peak strictly separate.
        site_direct = _add_relaxed_source(document, "DirectTS", energy=-99.60)
        _attach_relaxation_definition_row(
            document, site_direct, document.jobs[relaxation_job_id(document, site_direct)]
        )
        set_site_kind_for_charge(
            site_direct, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE
        )
        cand_direct = next(
            cand
            for cand in eligible_quantum_source_candidates(document)
            if cand.key == str(site_direct.id)
        )
        # Give DirectTS a stale unrelaxed pre-screen ZPE first -> MUST be rejected!
        _attach_phonon_result_for_candidate(
            document,
            cand_direct.key,
            {
                "muon_zpe_total_eV": 0.50,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
            },
            recorded_run_id=str(cand_direct.run.id),
        )
        stale_summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=cand_direct,
            neb_result=neb_result,
            neb_images=neb_images,
        )
        assert stale_summary.geometries_differ is True
        assert stale_summary.direct_saddle is not None
        assert stale_summary.direct_saddle.classical_forward_eV == pytest.approx(0.40)
        assert stale_summary.direct_saddle.quantum_forward_eV is None
        assert any(
            "unrelaxed pre-screen" in note for note in stale_summary.direct_saddle.provenance_notes
        )
        assert stale_summary.neb_peak is not None
        assert stale_summary.neb_peak.quantum_forward_eV is None
        assert any("geometries differ" in note for note in stale_summary.neb_peak.provenance_notes)

    def test_transition_states_excluded_from_equilibrium_clustering_and_barrier_endpoints(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.project_summary import latest_run_for_job
        from mufinder.services.source_candidates import (
            completed_muon_relaxation_sources,
            enumerate_energy_barrier_source_candidates,
            selected_energy_barrier_endpoint_keys,
        )

        eq_a = _add_relaxed_source(document, "EqA", energy=-100.0)
        eq_b = _add_relaxed_source(document, "EqB", energy=-99.9)
        ts_site = _add_relaxed_source(document, "TS1", energy=-99.5)
        set_site_kind_for_charge(ts_site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        for site in (eq_a, eq_b, ts_site):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )

        rows = [
            (
                site.label,
                POSITIVE_MUON_CHARGE_STATE,
                site.id,
                document.jobs[relaxation_job_id(document, site)],
            )
            for site in (eq_a, eq_b, ts_site)
        ]
        eq_sources = completed_muon_relaxation_sources(
            document,
            rows,
            run_for_job=lambda jid: latest_run_for_job(document, jid),
            total_energy_for_job=lambda jid: -100.0,
        )
        assert {src.site_id for src in eq_sources} == {eq_a.id, eq_b.id}

        all_sources = completed_muon_relaxation_sources(
            document,
            rows,
            run_for_job=lambda jid: latest_run_for_job(document, jid),
            total_energy_for_job=lambda jid: -100.0,
            include_transition_states=True,
        )
        assert {src.site_id for src in all_sources} == {eq_a.id, eq_b.id, ts_site.id}

        # Barrier endpoint pickers and path enumeration exclude TS sites.
        assert set(selected_energy_barrier_endpoint_keys(document)) == {str(eq_a.id), str(eq_b.id)}
        assert (
            enumerate_energy_barrier_source_candidates(document, str(eq_a.id), str(ts_site.id))
            == []
        )
        assert (
            enumerate_energy_barrier_source_candidates(document, str(ts_site.id), str(eq_b.id))
            == []
        )

    def test_evaluate_path_barriers_rejects_earlier_run_zpe_scalar_only_neb_and_disk_mismatch(
        self, document: ProjectDocument, tmp_path: Path
    ) -> None:
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.source_candidates import evaluate_path_barriers
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        site_is = _add_relaxed_source(document, "IS", energy=-100.0)
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0)
        site_ts = _add_relaxed_source(document, "TS", energy=-99.6)
        for site in (site_is, site_fs, site_ts):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        set_site_kind_for_charge(site_ts, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs, cand_ts = (
            by_key[str(site_is.id)],
            by_key[str(site_fs.id)],
            by_key[str(site_ts.id)],
        )

        # 1. ZPE recorded against an earlier relaxation run id is rejected after re-relaxation.
        _attach_phonon_result_for_candidate(
            document,
            cand_is.key,
            {"muon_zpe_total_eV": 0.90, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_is.run.id),
        )
        _attach_phonon_result_for_candidate(
            document,
            cand_ts.key,
            {"muon_zpe_total_eV": 0.55, "phonon_scope": "full_cell"},
            recorded_run_id=str(uuid4()),  # stale earlier run!
        )
        neb_scalar = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.42},
        )
        summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=cand_ts,
            neb_result=neb_scalar,
        )
        assert summary.direct_saddle is not None
        assert summary.direct_saddle.comparable is True
        assert summary.direct_saddle.quantum_forward_eV is None
        assert any("earlier" in note for note in summary.direct_saddle.provenance_notes)
        # Scalar-only NEB result never receives direct-saddle ZPE.
        assert summary.neb_peak is not None
        assert summary.neb_peak.classical_forward_eV == pytest.approx(0.42)
        assert summary.neb_peak.quantum_forward_eV is None
        assert any("geometry is unavailable" in note for note in summary.neb_peak.provenance_notes)

        # 2. Observed on-disk .param mismatch refuses direct-saddle comparability.
        dirs = {}
        for cand, cutoff in ((cand_is, 500), (cand_fs, 500), (cand_ts, 650)):
            job_dir = tmp_path / cand.job.label
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / f"{cand.job.label}.param").write_text(
                f"cut_off_energy : {cutoff} eV\nxc_functional : PBE\n",
                encoding="utf-8",
            )
            dirs[cand.job.id] = job_dir

        disk_summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=cand_ts,
            output_directory=lambda job: dirs.get(job.id),
        )
        assert disk_summary.direct_saddle is not None
        assert disk_summary.direct_saddle.comparable is False
        assert any(
            "cut_off_energy" in reason
            for reason in disk_summary.direct_saddle.incomparability_reasons
        )

    @pytest.mark.parametrize(
        ("stored", "reactant_calc", "product_calc", "problem"),
        [
            ("positive_muon", "positivemuon", "positivemuon", ""),
            ("muonium", "muonium", "muonium", ""),
            ("Mu", "muonium", "muonium", ""),
            (None, "muonium", "muonium", ""),
            ("positive_muon", None, None, ""),
            ("positive_muon", "muonium", "muonium", "do not match"),
            ("positive_muon", "positivemuon", "muonium", "do not match"),
            (None, "positivemuon", "muonium", "do not match"),
            (None, "positivemuon", None, "is not known"),
            (None, None, None, "is not known"),
            ("negative", "positivemuon", "positivemuon", "is not known"),
        ],
    )
    def test_hop_charge_state_problem(
        self,
        document: ProjectDocument,
        stored: str | None,
        reactant_calc: str | None,
        product_calc: str | None,
        problem: str,
    ) -> None:
        reactant = _add_relaxed_source(document, "A", energy=-100.0, muon=(0.25, 0.25, 0.25))
        product = _add_relaxed_source(document, "B", energy=-99.9, muon=(0.75, 0.25, 0.25))
        source = _serialized_path(reactant, product, document, charge_state=stored)
        for side, calc in (("reactant", reactant_calc), ("product", product_calc)):
            job_id = UUID(source[f"{side}_job_id"])
            if calc is None:
                del document.jobs[job_id]
            else:
                document.jobs[job_id].calc_type = f"castep_{calc}_relaxation"

        found = hop_charge_state_problem(document, source)
        assert problem in found if problem else found == ""

    def test_reclassified_endpoint_excluded_from_neb_submission_but_completed_band_readable(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE
        from mufinder.services.source_candidates import energy_barrier_source_stale_reason
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            set_stopping_site_kind,
        )
        from mufinder.workflow.energy_barriers import (
            NUDGED_ELASTIC_BAND_CALC_TYPE,
            NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        )

        reactant = _add_relaxed_source(document, "A", energy=-100.0, muon=(0.25, 0.25, 0.25))
        product = _add_relaxed_source(document, "B", energy=-99.9, muon=(0.75, 0.25, 0.25))
        for site in (reactant, product):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        reconcile_stopping_sites(document)

        unsubmitted = _serialized_path(reactant, product, document, key="path_unsub")
        running_src = _serialized_path(reactant, product, document, key="path_run")
        completed_src = _serialized_path(reactant, product, document, key="path_done")
        document.ui_state["energy_barriers_form"] = {
            "generated_sources": [unsubmitted, running_src, completed_src],
        }

        neb_running = Job(
            label="neb_run",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            status=JobStatus.ACTIVE,
            activity=JobActivity.RUNNING,
        )
        document.jobs[neb_running.id] = neb_running
        neb_job = Job(
            label="neb_done",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        document.jobs[neb_job.id] = neb_job
        neb_run = CalculationRun(job_id=neb_job.id, status=JobStatus.COMPLETED)
        neb_res = Result(
            calculation_run_id=neb_run.id,
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.45},
        )
        neb_run.result_id = neb_res.id
        document.runs[neb_run.id] = neb_run
        document.results[neb_res.id] = neb_res
        neb_def = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
            parameters={
                "job_ids_by_label": {
                    "path_run": str(neb_running.id),
                    "path_done": str(neb_job.id),
                },
                "configuration": {"sources": [dict(running_src), dict(completed_src)]},
            },
        )
        document.calculations[neb_def.id] = neb_def

        # Before reclassification, all three paths are listed.
        assert [c.key for c in energy_barrier_neb_source_candidates(document)] == [
            "path_done",
            "path_run",
            "path_unsub",
        ]

        # Reclassify reactant -> transition_state.
        reactant_record = next(
            rec
            for rec in document.stopping_sites.values()
            if rec.representative_site_id == reactant.id
        )
        set_stopping_site_kind(document, reactant_record.id, SITE_KIND_TRANSITION_STATE)

        # All three report a stale reason; the UNSUBMITTED path is excluded from default NEB
        # candidates, while bound running/completed paths stay listed so job statuses stay intact!
        assert energy_barrier_source_stale_reason(document, unsubmitted) != ""
        assert energy_barrier_source_stale_reason(document, running_src) != ""
        assert energy_barrier_source_stale_reason(document, completed_src) != ""
        assert [c.key for c in energy_barrier_neb_source_candidates(document)] == [
            "path_done",
            "path_run",
        ]
        assert [
            c.key for c in energy_barrier_neb_source_candidates(document, include_stale=True)
        ] == [
            "path_done",
            "path_run",
            "path_unsub",
        ]

        # Completed historical NEB band remains readable via completed/by-job lookups.
        completed_list = completed_energy_barrier_neb_candidates(document)
        assert [c.job.id for c in completed_list] == [neb_job.id]
        by_job = energy_barrier_neb_sources_by_job_id(document, [neb_def])
        assert neb_job.id in by_job

    def test_evaluate_path_barriers_refuses_mismatched_charge_saddle_on_neb_peak(
        self,
        document: ProjectDocument,
    ) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        host = _host(document)
        lat = tuple(tuple(float(v) for v in row) for row in host.lattice_vectors)
        host_cart = tuple(
            tuple(float(v) for v in (np.asarray(pos) @ np.asarray(host.lattice_vectors)).tolist())
            for pos in host.fractional_positions
        )

        def _img(label: str, rc: float, energy: float, muon_frac: tuple[float, float, float]):
            mu_cart = tuple(
                float(v)
                for v in (np.asarray(muon_frac) @ np.asarray(host.lattice_vectors)).tolist()
            )
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=lat,
                species=(*host.species, "H:mu"),
                cartesian_positions=(*host_cart, mu_cart),
                forces=tuple((0.0, 0.0, 0.0) for _ in range(len(host.species) + 1)),
            )

        neb_images = [
            _img("REA", 0.0, -100.0, (0.25, 0.25, 0.25)),
            _img("TST", 0.5, -99.55, (0.50, 0.25, 0.25)),
            _img("PRO", 1.0, -100.0, (0.75, 0.25, 0.25)),
        ]
        neb_result = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.45, "image_energies_eV": [-100.0, -99.55, -100.0]},
        )
        document.results[neb_result.id] = neb_result

        site_is = _add_relaxed_source(document, "IS", energy=-100.0, muon=(0.25, 0.25, 0.25))
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0, muon=(0.75, 0.25, 0.25))
        for site in (site_is, site_fs):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs = by_key[str(site_is.id)], by_key[str(site_fs.id)]

        _attach_phonon_result_for_candidate(
            document,
            cand_is.key,
            {"muon_zpe_total_eV": 0.90, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_is.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_is.structure),
        )
        # Promote NEB peak with MUONIUM charge state (different from positive_muon endpoints!),
        # even though its geometry fingerprint is byte-for-byte identical to the NEB peak!
        mu0_record = promote_neb_peak_to_transition_state(
            document,
            neb_result,
            images=neb_images,
            charge_state=MUONIUM_CHARGE_STATE,
            label="ts_mu0_same_geom",
        )
        mu0_saddle = phonon_source_candidate_by_key(document, mu0_record.source_key)
        assert mu0_saddle is not None
        _attach_phonon_result_for_candidate(
            document,
            mu0_saddle.key,
            {
                "muon_zpe_total_eV": 0.50,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": mu0_saddle.geometry_fingerprint,
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": -400.0},
                    {"mode_index": 2, "frequency_cm": 1700.0},
                    {"mode_index": 3, "frequency_cm": 1900.0},
                ],
            },
            recorded_fingerprint=mu0_saddle.geometry_fingerprint,
        )

        summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=mu0_saddle,
            neb_result=neb_result,
            neb_images=neb_images,
        )
        assert summary.neb_peak is not None
        assert summary.neb_peak.comparable is True
        assert summary.neb_peak.classical_forward_eV == pytest.approx(0.45)
        assert summary.neb_peak.saddle_zpe_eV is None
        assert summary.neb_peak.saddle_verdict is None
        assert summary.neb_peak.quantum_forward_eV is None
        assert any("charge state" in note for note in summary.neb_peak.provenance_notes)
        assert summary.direct_saddle is not None
        assert summary.direct_saddle.comparable is False
        assert summary.direct_saddle.saddle_zpe_eV is None
        assert summary.direct_saddle.saddle_verdict is None

    def test_evaluate_path_barriers_checks_neb_endpoint_revision_per_direction(
        self,
        document: ProjectDocument,
    ) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import (
            NUDGED_ELASTIC_BAND_CALC_TYPE,
            NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        )

        host = _host(document)
        lat = tuple(tuple(float(v) for v in row) for row in host.lattice_vectors)
        host_cart = tuple(
            tuple(float(v) for v in (np.asarray(pos) @ np.asarray(host.lattice_vectors)).tolist())
            for pos in host.fractional_positions
        )

        def _img(label: str, rc: float, energy: float, muon_frac: tuple[float, float, float]):
            mu_cart = tuple(
                float(v)
                for v in (np.asarray(muon_frac) @ np.asarray(host.lattice_vectors)).tolist()
            )
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=lat,
                species=(*host.species, "H:mu"),
                cartesian_positions=(*host_cart, mu_cart),
                forces=tuple((0.0, 0.0, 0.0) for _ in range(len(host.species) + 1)),
            )

        neb_images = [
            _img("REA", 0.0, -100.0, (0.25, 0.25, 0.25)),
            _img("TST", 0.5, -99.55, (0.50, 0.25, 0.25)),
            _img("PRO", 1.0, -99.90, (0.75, 0.25, 0.25)),
        ]
        site_is = _add_relaxed_source(document, "IS", energy=-100.0, muon=(0.25, 0.25, 0.25))
        site_fs = _add_relaxed_source(document, "FS", energy=-99.90, muon=(0.75, 0.25, 0.25))
        for site in (site_is, site_fs):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs = by_key[str(site_is.id)], by_key[str(site_fs.id)]

        # Bind NEB job to a snapshot whose reactant_run_id is an OLDER run (simulating reactant
        # re-relaxation), while product_run_id still matches cand_fs.run.id!
        neb_job = Job(
            label="neb_rev",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        document.jobs[neb_job.id] = neb_job
        neb_run = CalculationRun(job_id=neb_job.id, status=JobStatus.COMPLETED)
        neb_result = Result(
            calculation_run_id=neb_run.id,
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.45, "image_energies_eV": [-100.0, -99.55, -99.90]},
        )
        neb_run.result_id = neb_result.id
        document.runs[neb_run.id] = neb_run
        document.results[neb_result.id] = neb_result
        neb_def = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
            parameters={
                "job_ids_by_label": {"path_1": str(neb_job.id)},
                "configuration": {
                    "sources": [
                        {
                            "key": "path_1",
                            "reactant_run_id": str(uuid4()),  # earlier run!
                            "product_run_id": str(cand_fs.run.id),  # unchanged!
                        }
                    ]
                },
            },
        )
        document.calculations[neb_def.id] = neb_def

        for cand, zpe in ((cand_is, 0.90), (cand_fs, 0.85)):
            _attach_phonon_result_for_candidate(
                document,
                cand.key,
                {"muon_zpe_total_eV": zpe, "phonon_scope": "full_cell"},
                recorded_run_id=str(cand.run.id),
                recorded_fingerprint=structure_geometry_fingerprint(cand.structure),
            )
        promoted = promote_neb_peak_to_transition_state(
            document, neb_result, images=neb_images, label="ts_peak_rev"
        )
        saddle = phonon_source_candidate_by_key(document, promoted.source_key)
        assert saddle is not None
        _attach_phonon_result_for_candidate(
            document,
            saddle.key,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": saddle.geometry_fingerprint,
            },
            recorded_fingerprint=saddle.geometry_fingerprint,
        )

        summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=saddle,
            neb_result=neb_result,
            neb_images=neb_images,
        )
        assert summary.neb_peak is not None
        assert summary.neb_peak.classical_forward_eV == pytest.approx(0.45)
        assert summary.neb_peak.classical_reverse_eV == pytest.approx(0.35)
        assert summary.neb_peak.reactant_zpe_eV is None
        assert summary.neb_peak.quantum_forward_eV is None
        assert any("re-relaxed" in note for note in summary.neb_peak.provenance_notes)
        # Unchanged product direction STILL gets its quantum-corrected reverse barrier!
        assert summary.neb_peak.product_zpe_eV == pytest.approx(0.85)
        assert summary.neb_peak.quantum_reverse_eV == pytest.approx(0.35 + 0.55 - 0.85)

        # Also test fallback geometry check when no run_id is recorded on the band:
        # if product geometry no longer matches neb_images[-1], product ZPE is excluded.
        unlinked_neb = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.45, "image_energies_eV": [-100.0, -99.55, -99.90]},
        )
        shifted_images = [
            neb_images[0],
            neb_images[1],
            _img("PRO", 1.0, -99.90, (0.70, 0.25, 0.25)),  # differs from cand_fs (0.75, 0.25, 0.25)
        ]
        geom_summary = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=saddle,
            neb_result=unlinked_neb,
            neb_images=shifted_images,
        )
        assert geom_summary.neb_peak is not None
        assert geom_summary.neb_peak.quantum_forward_eV == pytest.approx(0.45 + 0.55 - 0.90)
        assert geom_summary.neb_peak.quantum_reverse_eV is None
        assert any("does not match" in note for note in geom_summary.neb_peak.provenance_notes)

    def test_phonon_result_source_state_rejects_disagreement_between_row_and_result(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.services.source_candidates import (
            PHONON_JOB_MAPPING,
            PHONON_SOURCE_FINGERPRINT_MAPPING,
            PHONON_SOURCE_RUN_MAPPING,
            phonon_result_source_state,
            structure_geometry_fingerprint,
        )
        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

        _add_relaxed_source(document, "IS", energy=-100.0)
        cand = eligible_quantum_source_candidates(document)[0]
        current_fp = structure_geometry_fingerprint(cand.structure)
        old_fp = "0" * len(current_fp)
        old_run = str(uuid4())

        phonon_job = Job(
            label="phonon_conflict",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        document.jobs[phonon_job.id] = phonon_job
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={
                PHONON_JOB_MAPPING: {cand.key: str(phonon_job.id)},
                PHONON_SOURCE_RUN_MAPPING: {cand.key: str(cand.run.id)},
                PHONON_SOURCE_FINGERPRINT_MAPPING: {cand.key: current_fp},
            },
        )

        # Fingerprint conflict: row says current_fp, result.data says old_fp -> EARLIER!
        fp_conflict = Result(
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"muon_zpe_total_eV": 0.90, "source_geometry_fingerprint": old_fp},
        )
        assert (
            phonon_result_source_state(cand, definition, phonon_job, fp_conflict)
            is PhononZpeSource.EARLIER
        )

        # Run-id conflict: row says current run, result.data says old_run -> EARLIER!
        run_conflict = Result(
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={
                "muon_zpe_total_eV": 0.90,
                "source_relaxation_run_id": old_run,
                "source_geometry_fingerprint": current_fp,
            },
        )
        assert (
            phonon_result_source_state(cand, definition, phonon_job, run_conflict)
            is PhononZpeSource.EARLIER
        )

    def test_compare_relaxation_comparability_requires_verified_settings_evidence(
        self, document: ProjectDocument, tmp_path: Path
    ) -> None:
        from mufinder.services.source_candidates import (
            compare_relaxation_comparability,
            evaluate_path_barriers,
        )

        site_a = _add_relaxed_source(document, "A", energy=-100.0)
        site_b = _add_relaxed_source(document, "B", energy=-99.5)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_a, cand_b = by_key[str(site_a.id)], by_key[str(site_b.id)]

        # 1. Missing rows for ALL candidates with no output_directory -> comparable=False!
        no_evidence = compare_relaxation_comparability(document, (cand_a, cand_b))
        assert no_evidence.comparable is False
        assert any("unavailable" in reason for reason in no_evidence.reasons)
        summary = evaluate_path_barriers(document, reactant=cand_a, product=cand_b)
        assert summary.endpoints_comparable is False

        # 2. One missing row + output_directory returning None/empty dir -> STILL comparable=False!
        _attach_relaxation_definition_row(
            document, site_a, document.jobs[relaxation_job_id(document, site_a)]
        )
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        missing_disk = compare_relaxation_comparability(
            document,
            (cand_a, cand_b),
            output_directory=lambda _job: empty_dir,
        )
        assert missing_disk.comparable is False
        assert any("unavailable" in reason for reason in missing_disk.reasons)

        # 3. Missing rows on one/all candidates, but readable matching .param files for EVERY site -> True!
        dirs = {}
        for cand in (cand_a, cand_b):
            job_dir = tmp_path / cand.job.label
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / f"{cand.job.label}.param").write_text(
                "cut_off_energy : 600 eV\nxc_functional : PBE\n",
                encoding="utf-8",
            )
            dirs[cand.job.id] = job_dir
        disk_verified = compare_relaxation_comparability(
            document,
            (cand_a, cand_b),
            output_directory=lambda job: dirs.get(job.id),
        )
        assert disk_verified.comparable is True

    def test_neb_endpoint_structure_id_alone_is_not_revision_evidence(
        self,
        document: ProjectDocument,
    ) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        host = _host(document)
        lat = tuple(tuple(float(v) for v in row) for row in host.lattice_vectors)
        host_cart = tuple(
            tuple(float(v) for v in (np.asarray(pos) @ np.asarray(host.lattice_vectors)).tolist())
            for pos in host.fractional_positions
        )

        def _img(label: str, rc: float, energy: float, muon_frac: tuple[float, float, float]):
            mu_cart = tuple(
                float(v)
                for v in (np.asarray(muon_frac) @ np.asarray(host.lattice_vectors)).tolist()
            )
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=lat,
                species=(*host.species, "H:mu"),
                cartesian_positions=(*host_cart, mu_cart),
                forces=tuple((0.0, 0.0, 0.0) for _ in range(len(host.species) + 1)),
            )

        site_is = _add_relaxed_source(document, "IS", energy=-100.0, muon=(0.25, 0.25, 0.25))
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0, muon=(0.75, 0.25, 0.25))
        for site in (site_is, site_fs):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs = by_key[str(site_is.id)], by_key[str(site_fs.id)]

        for cand, zpe in ((cand_is, 0.90), (cand_fs, 0.85)):
            _attach_phonon_result_for_candidate(
                document,
                cand.key,
                {"muon_zpe_total_eV": zpe, "phonon_scope": "full_cell"},
                recorded_run_id=str(cand.run.id),
                recorded_fingerprint=structure_geometry_fingerprint(cand.structure),
            )

        # 1. NEB result records ONLY matching structure IDs (no run_id, no fingerprint, no images):
        #    because continued relaxations mutate coordinates in place under the same structure ID,
        #    matching structure ID alone must NOT accept endpoint ZPEs!
        struct_only_neb = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={
                "barrier_height_eV": 0.45,
                "image_energies_eV": [-100.0, -99.55, -100.0],
                "reactant_structure_id": str(cand_is.structure.id),
                "product_structure_id": str(cand_fs.structure.id),
            },
        )
        summary_no_images = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            neb_result=struct_only_neb,
        )
        assert summary_no_images.neb_peak is not None
        assert summary_no_images.neb_peak.reactant_zpe_eV is None
        assert summary_no_images.neb_peak.product_zpe_eV is None
        assert summary_no_images.neb_peak.quantum_forward_eV is None

        # 2. With neb_images matching the current coordinates, endpoint ZPEs ARE accepted; if
        #    cand_is's coordinates are then replaced in place under the SAME structure ID, its
        #    endpoint ZPE is rejected!
        neb_images = [
            _img("REA", 0.0, -100.0, (0.25, 0.25, 0.25)),
            _img("TST", 0.5, -99.55, (0.50, 0.25, 0.25)),
            _img("PRO", 1.0, -100.0, (0.75, 0.25, 0.25)),
        ]
        document.results[struct_only_neb.id] = struct_only_neb
        promoted = promote_neb_peak_to_transition_state(
            document, struct_only_neb, images=neb_images, label="ts_struct_check"
        )
        saddle = phonon_source_candidate_by_key(document, promoted.source_key)
        assert saddle is not None
        _attach_phonon_result_for_candidate(
            document,
            saddle.key,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": saddle.geometry_fingerprint,
            },
            recorded_fingerprint=saddle.geometry_fingerprint,
        )
        # Replace cand_is coordinates in place under the SAME structure ID (continued relaxation).
        cand_is.structure.fractional_positions[-1] = [0.27, 0.25, 0.25]
        _attach_phonon_result_for_candidate(
            document,
            cand_is.key,
            {"muon_zpe_total_eV": 0.90, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_is.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_is.structure),
        )
        summary_mutated = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=saddle,
            neb_result=struct_only_neb,
            neb_images=neb_images,
        )
        assert summary_mutated.neb_peak is not None
        assert summary_mutated.neb_peak.reactant_zpe_eV is None
        assert summary_mutated.neb_peak.quantum_forward_eV is None
        assert summary_mutated.neb_peak.product_zpe_eV == pytest.approx(0.85)
        assert summary_mutated.neb_peak.quantum_reverse_eV == pytest.approx(0.45 + 0.55 - 0.85)

    def test_compare_relaxation_comparability_compares_explicit_kpoints_list(
        self, document: ProjectDocument, tmp_path: Path
    ) -> None:
        from mufinder.services.source_candidates import compare_relaxation_comparability

        site_a = _add_relaxed_source(document, "A", energy=-100.0)
        site_b = _add_relaxed_source(document, "B", energy=-99.5)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_a, cand_b = by_key[str(site_a.id)], by_key[str(site_b.id)]

        def _write_inputs(cand, *, cell_kpoints: str) -> Path:
            job_dir = tmp_path / cand.job.label
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / f"{cand.job.label}.param").write_text(
                "cut_off_energy : 600 eV\nxc_functional : PBE\n",
                encoding="utf-8",
            )
            (job_dir / f"{cand.job.label}.cell").write_text(
                "%BLOCK LATTICE_CART\n"
                "  5.0 0.0 0.0\n"
                "  0.0 5.0 0.0\n"
                "  0.0 0.0 5.0\n"
                "%ENDBLOCK LATTICE_CART\n"
                "%BLOCK POSITIONS_FRAC\n"
                "  Si 0.0 0.0 0.0\n"
                "%ENDBLOCK POSITIONS_FRAC\n"
                f"{cell_kpoints}\n",
                encoding="utf-8",
            )
            return job_dir

        # 1. Identical %BLOCK KPOINTS_LIST -> comparable=True.
        list_1 = "%BLOCK KPOINTS_LIST\n  0.0 0.0 0.0 0.5\n  0.5 0.5 0.5 0.5\n%ENDBLOCK KPOINTS_LIST"
        dirs = {
            cand_a.job.id: _write_inputs(cand_a, cell_kpoints=list_1),
            cand_b.job.id: _write_inputs(cand_b, cell_kpoints=list_1),
        }
        same_list = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs.get(job.id)
        )
        assert same_list.comparable is True

        # 2. Differing weights/coordinates in %BLOCK KPOINTS_LIST -> comparable=False.
        list_2 = (
            "%BLOCK KPOINTS_LIST\n  0.0 0.0 0.0 0.25\n  0.5 0.5 0.5 0.75\n%ENDBLOCK KPOINTS_LIST"
        )
        dirs[cand_b.job.id] = _write_inputs(cand_b, cell_kpoints=list_2)
        diff_weights = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs.get(job.id)
        )
        assert diff_weights.comparable is False
        assert any("kpoints_list" in reason for reason in diff_weights.reasons)

        # 3. One explicit KPOINTS_LIST vs one KPOINT_MP_GRID -> comparable=False.
        dirs[cand_b.job.id] = _write_inputs(cand_b, cell_kpoints="KPOINT_MP_GRID 2 2 2")
        mixed_scheme = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs.get(job.id)
        )
        assert mixed_scheme.comparable is False
        assert any("kpoints_list" in reason for reason in mixed_scheme.reasons)


class TestSourceCandidatesTransitionStatesAndHessianEvaluation:
    def test_dual_charge_unrelaxed_ts_uses_requested_charge_position_not_primary_relaxed(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import (
            SITE_KIND_TRANSITION_STATE,
            set_site_kind_for_charge,
        )
        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            eligible_phonon_source_candidates,
        )
        from mufinder.services.stopping_sites import reconcile_stopping_sites

        # Positive muon is relaxed at (0.20, 0.30, 0.40), while initial position is (0.50, 0.25, 0.25).
        site = _add_relaxed_source(document, "DualPos", energy=-100.0, muon=(0.20, 0.30, 0.40))
        site.initial_fractional_position = [0.50, 0.25, 0.25]
        site.relaxed_fractional_position = [0.20, 0.30, 0.40]
        # Mark muonium as an unrelaxed transition state with NO seed_structure_id!
        set_site_kind_for_charge(site, MUONIUM_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        site.properties["transition_state"] = {
            "by_charge": {
                MUONIUM_CHARGE_STATE: {
                    "origin": "manual",
                    "seed_site_fractional": [0.55, 0.25, 0.25],
                }
            }
        }
        reconcile_stopping_sites(document)

        mu0_record = next(
            rec
            for rec in document.stopping_sites.values()
            if rec.representative_site_id == site.id and rec.charge_state == MUONIUM_CHARGE_STATE
        )
        candidates = eligible_phonon_source_candidates(
            document, include_unrelaxed_transition_states=True
        )
        mu0_cand = next(item for item in candidates if item.key == mu0_record.source_key)
        assert isinstance(mu0_cand, UnrelaxedTransitionStateSource)
        # Structure muon position must match the muonium TS seed (0.55, 0.25, 0.25), NOT positive_muon's
        # relaxed position (0.20, 0.30, 0.40), and must agree with the reconciled catalogue record!
        assert mu0_cand.structure.fractional_positions[-1] == pytest.approx([0.55, 0.25, 0.25])
        assert mu0_record.fractional_position == pytest.approx([0.55, 0.25, 0.25])

    def test_endpoint_helpers_exclude_transition_states_even_when_available_keys_passed(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.source_candidates import (
            eligible_energy_barrier_endpoint_candidates,
            selected_energy_barrier_endpoint_keys,
        )
        from mufinder.services.stopping_sites import create_transition_state_site

        eq_a = _add_relaxed_source(document, "EqA", energy=-100.0)
        eq_b = _add_relaxed_source(document, "EqB", energy=-99.9)
        ts_relaxed = _add_relaxed_source(document, "TSRel", energy=-99.5)
        set_site_kind_for_charge(ts_relaxed, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        ts_unrelaxed = create_transition_state_site(document, (0.5, 0.25, 0.25), label="TSUnrel")

        # 1. Dedicated helper excludes transition states.
        endpoint_keys = [c.key for c in eligible_energy_barrier_endpoint_candidates(document)]
        assert set(endpoint_keys) == {str(eq_a.id), str(eq_b.id)}

        # 2. Explicit available_keys containing relaxed and unrelaxed TS keys still filters them out,
        #    even when ui_state previously stored a TS key as the selected reactant!
        document.ui_state["energy_barriers_form"] = {
            "selected_reactant_key": str(ts_relaxed.id),
            "selected_product_key": ts_unrelaxed.source_key,
        }
        first, second = selected_energy_barrier_endpoint_keys(
            document,
            available_keys=[
                str(ts_relaxed.id),
                ts_unrelaxed.source_key,
                str(eq_a.id),
                str(eq_b.id),
            ],
        )
        assert (first, second) == (str(eq_a.id), str(eq_b.id))

    def test_evaluate_path_barriers_rejects_wrong_mass_unstable_endpoints_and_invalid_saddles(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.quantum_results import HessianVerdictKind
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import create_transition_state_site

        site_is = _add_relaxed_source(document, "IS", energy=-100.0, muon=(0.25, 0.25, 0.25))
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0, muon=(0.75, 0.25, 0.25))
        site_ts = _add_relaxed_source(document, "TS", energy=-99.60, muon=(0.50, 0.25, 0.25))
        for site in (site_is, site_fs, site_ts):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        set_site_kind_for_charge(site_ts, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs, cand_ts = (
            by_key[str(site_is.id)],
            by_key[str(site_fs.id)],
            by_key[str(site_ts.id)],
        )

        valid_eq_modes = [
            {"mode_index": 1, "frequency_cm": 1200.0},
            {"mode_index": 2, "frequency_cm": 1400.0},
            {"mode_index": 3, "frequency_cm": 1600.0},
        ]
        valid_saddle_modes = [
            {"mode_index": 1, "frequency_cm": -420.0},
            {"mode_index": 2, "frequency_cm": 1520.0},
            {"mode_index": 3, "frequency_cm": 1910.0},
        ]

        def _set_zpe(cand, payload: dict[str, object]) -> None:
            _attach_phonon_result_for_candidate(
                document,
                cand.key,
                payload,
                recorded_run_id=str(cand.run.id),
                recorded_fingerprint=structure_geometry_fingerprint(cand.structure),
            )

        # Baseline valid 1st-order muon_only saddle + valid 3-positive-mode endpoints succeeds.
        _set_zpe(
            cand_is,
            {
                "muon_zpe_total_eV": 0.90,
                "phonon_scope": "muon_only",
                "muon_zpe_modes": valid_eq_modes,
            },
        )
        _set_zpe(
            cand_fs,
            {
                "muon_zpe_total_eV": 0.90,
                "phonon_scope": "muon_only",
                "muon_zpe_modes": valid_eq_modes,
            },
        )
        _set_zpe(
            cand_ts,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "muon_zpe_modes": valid_saddle_modes,
            },
        )
        ok = evaluate_path_barriers(document, reactant=cand_is, product=cand_fs, saddle=cand_ts)
        assert ok.direct_saddle is not None
        assert ok.direct_saddle.quantum_forward_eV == pytest.approx(0.40 + 0.55 - 0.90)

        # 1. Wrong muon mass warning on saddle rejects saddle ZPE.
        _set_zpe(
            cand_ts,
            {
                "muon_zpe_total_eV": 0.18,
                "phonon_scope": "muon_only",
                "muon_zpe_modes": valid_saddle_modes,
                "phonon_warnings": ["Muon mass 1.00794 amu differs from expected 0.113429 amu."],
            },
        )
        bad_mass = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=cand_ts
        )
        assert bad_mass.direct_saddle is not None
        assert bad_mass.direct_saddle.saddle_zpe_eV is None
        assert bad_mass.direct_saddle.quantum_forward_eV is None
        assert any("warning" in note for note in bad_mass.direct_saddle.provenance_notes)

        # 2. Invalid saddle Morse index (2nd-order ridge, local minimum, near-zero, host instability).
        for bad_payload, expected_kind in (
            (
                {
                    "muon_zpe_total_eV": 0.25,
                    "phonon_scope": "muon_only",
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -450.0},
                        {"mode_index": 2, "frequency_cm": -200.0},
                        {"mode_index": 3, "frequency_cm": 1775.0},
                    ],
                },
                HessianVerdictKind.HIGHER_ORDER_SADDLE,
            ),
            (
                {
                    "muon_zpe_total_eV": 0.85,
                    "phonon_scope": "muon_only",
                    "muon_zpe_modes": valid_eq_modes,
                },
                HessianVerdictKind.LOCAL_MINIMUM,
            ),
            (
                {
                    "muon_zpe_total_eV": 0.55,
                    "phonon_scope": "muon_only",
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -3.0},
                        {"mode_index": 2, "frequency_cm": 1520.0},
                        {"mode_index": 3, "frequency_cm": 1910.0},
                    ],
                },
                HessianVerdictKind.NEAR_ZERO_MODE,
            ),
            (
                {
                    "muon_zpe_total_eV": 0.55,
                    "phonon_scope": "full_cell",
                    "muon_zpe_modes": valid_saddle_modes,
                    "phonon_mode_eigenvalues_cm": [
                        -420.0,
                        -65.0,
                        -0.4,
                        0.0,
                        0.3,
                        210.0,
                        1520.0,
                        1910.0,
                    ],
                },
                HessianVerdictKind.HOST_INSTABILITY,
            ),
        ):
            _set_zpe(cand_ts, bad_payload)
            res = evaluate_path_barriers(
                document, reactant=cand_is, product=cand_fs, saddle=cand_ts
            )
            assert res.direct_saddle is not None
            assert res.direct_saddle.saddle_verdict is not None
            assert res.direct_saddle.saddle_verdict.kind is expected_kind
            assert res.direct_saddle.saddle_zpe_eV is None
            assert res.direct_saddle.quantum_forward_eV is None
            assert any("excluded" in note for note in res.direct_saddle.provenance_notes)
            # The page's words: a count of unstable modes, never a saddle's order.
            assert not any(
                _SADDLE_ORDER_CLAIM.search(note) for note in res.direct_saddle.provenance_notes
            )

        # 3. Non-stationary constrained relaxation force stored ONLY on relaxation Result.data
        #    (not duplicated onto phonon Result.data) must be caught via fallback!
        _set_zpe(
            cand_ts,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "muon_zpe_modes": valid_saddle_modes,
            },
        )
        ts_relax_result = document.results[cand_ts.run.result_id]
        ts_relax_result.data["unconstrained_muon_force_eV_per_A"] = 0.25
        ts_relax_result.data["geom_force_tol_eV_per_A"] = 0.05
        non_stat = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=cand_ts
        )
        assert non_stat.direct_saddle is not None
        assert non_stat.direct_saddle.saddle_verdict is not None
        assert non_stat.direct_saddle.saddle_verdict.kind is HessianVerdictKind.NON_STATIONARY_FORCE
        assert non_stat.direct_saddle.saddle_zpe_eV is None
        assert non_stat.direct_saddle.quantum_forward_eV is None
        ts_relax_result.data.pop("unconstrained_muon_force_eV_per_A")

        # 4. Unstable endpoint (non-positive muon mode on IS) rejects IS ZPE while keeping FS ZPE.
        _set_zpe(
            cand_is,
            {
                "muon_zpe_total_eV": 0.60,
                "phonon_scope": "muon_only",
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": -110.0},
                    {"mode_index": 2, "frequency_cm": 1400.0},
                    {"mode_index": 3, "frequency_cm": 1600.0},
                ],
            },
        )
        bad_ep = evaluate_path_barriers(document, reactant=cand_is, product=cand_fs, saddle=cand_ts)
        assert bad_ep.direct_saddle is not None
        assert bad_ep.direct_saddle.reactant_zpe_eV is None
        assert bad_ep.direct_saddle.quantum_forward_eV is None
        assert bad_ep.direct_saddle.product_zpe_eV == pytest.approx(0.90)
        assert bad_ep.direct_saddle.quantum_reverse_eV == pytest.approx(0.40 + 0.55 - 0.90)
        assert any("non-positive" in note for note in bad_ep.direct_saddle.provenance_notes)

        # 5. Unrelaxed TS with NO ZPE -> uses_unrelaxed_saddle_zpe is False; with ZPE and
        #    allow_unrelaxed_saddle_zpe=False -> saddle_zpe_eV is None & uses_unrelaxed_saddle_zpe=False;
        #    with 3-mode ridge pre-screen -> rejected!
        unrel_rec = create_transition_state_site(document, (0.50, 0.25, 0.25), label="unrel_ts")
        unrel_src = phonon_source_candidate_by_key(document, unrel_rec.source_key)
        assert unrel_src is not None
        no_zpe = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=unrel_src
        )
        assert no_zpe.direct_saddle is not None
        assert no_zpe.direct_saddle.saddle_zpe_eV is None
        assert no_zpe.direct_saddle.uses_unrelaxed_saddle_zpe is False

        _attach_phonon_result_for_candidate(
            document,
            unrel_src.key,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": unrel_src.geometry_fingerprint,
                "muon_zpe_modes": valid_saddle_modes,
            },
            recorded_fingerprint=unrel_src.geometry_fingerprint,
        )
        disallowed = evaluate_path_barriers(
            document,
            reactant=cand_is,
            product=cand_fs,
            saddle=unrel_src,
            allow_unrelaxed_saddle_zpe=False,
        )
        assert disallowed.direct_saddle is not None
        assert disallowed.direct_saddle.saddle_zpe_eV is None
        assert disallowed.direct_saddle.uses_unrelaxed_saddle_zpe is False

        _attach_phonon_result_for_candidate(
            document,
            unrel_src.key,
            {
                "muon_zpe_total_eV": 0.25,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": unrel_src.geometry_fingerprint,
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": -450.0},
                    {"mode_index": 2, "frequency_cm": -200.0},
                    {"mode_index": 3, "frequency_cm": 1775.0},
                ],
            },
            recorded_fingerprint=unrel_src.geometry_fingerprint,
        )
        unrel_ridge = evaluate_path_barriers(
            document, reactant=cand_is, product=cand_fs, saddle=unrel_src
        )
        assert unrel_ridge.direct_saddle is not None
        assert unrel_ridge.direct_saddle.saddle_zpe_eV is None
        assert unrel_ridge.direct_saddle.uses_unrelaxed_saddle_zpe is False
        assert any(
            note.startswith("Unrelaxed transition-state ZPE was excluded: its Hessian reads ")
            for note in unrel_ridge.direct_saddle.provenance_notes
        )
        assert not any(
            _SADDLE_ORDER_CLAIM.search(note) for note in unrel_ridge.direct_saddle.provenance_notes
        )

    def test_geometry_fingerprint_cell_face_continuity_and_ts_permutation_and_symmetry_matching(
        self,
        document: ProjectDocument,
    ) -> None:
        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        host = _host(document)
        # 1. Cell-face continuity: +2e-8 and -2e-8 (and 1.0 - 1e-12) must hash identically.
        s_pos = Structure(
            label="pos",
            lattice_vectors=[list(r) for r in host.lattice_vectors],
            species=["Si", "H:mu"],
            fractional_positions=[[2e-8, 0.5, 0.0], [0.25, 0.25, 0.25]],
        )
        s_neg = Structure(
            label="neg",
            lattice_vectors=[list(r) for r in host.lattice_vectors],
            species=["Si", "H:mu"],
            fractional_positions=[[-2e-8, 0.5, 1.0 - 1e-12], [0.25, 0.25, 0.25]],
        )
        assert structure_geometry_fingerprint(s_pos) == structure_geometry_fingerprint(s_neg)

        # 2. Symmetric hop SiteA -> SiteA where PRO is a crystal symmetry image of SiteA
        #    AND peak image has reordered species + 1e-7 Å Bohr round-trip noise.
        lat = np.asarray(host.lattice_vectors, dtype=float)
        site_a = _add_relaxed_source(document, "SiteA", energy=-100.0, muon=(0.25, 0.25, 0.25))
        _attach_relaxation_definition_row(
            document, site_a, document.jobs[relaxation_job_id(document, site_a)]
        )
        cand_a = next(
            c for c in eligible_quantum_source_candidates(document) if c.key == str(site_a.id)
        )
        # Add a small local host distortion to SiteA and its inversion image to PRO.
        cand_a.structure.fractional_positions[0] = [0.01, 0.0, 0.0]
        _attach_phonon_result_for_candidate(
            document,
            cand_a.key,
            {"muon_zpe_total_eV": 0.90, "phonon_scope": "full_cell"},
            recorded_run_id=str(cand_a.run.id),
            recorded_fingerprint=structure_geometry_fingerprint(cand_a.structure),
        )

        def _img_from_frac(
            label: str, rc: float, energy: float, species: tuple[str, ...], fracs: list[list[float]]
        ) -> TransitionStateImage:
            carts = tuple(
                tuple(float(v) for v in (np.asarray(pos, dtype=float) @ lat).tolist())
                for pos in fracs
            )
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=tuple(tuple(float(v) for v in row) for row in lat.tolist()),
                species=species,
                cartesian_positions=carts,
                forces=tuple((0.0, 0.0, 0.0) for _ in species),
            )

        # Inversion (-x, -y, -z) maps (0.01, 0, 0) -> (0.99, 0, 0), (0.5, 0.5, 0.5) -> (0.5, 0.5, 0.5),
        # and muon (0.25, 0.25, 0.25) -> (0.75, 0.75, 0.75)!
        rea_img = _img_from_frac(
            "REA",
            0.0,
            -100.0,
            ("Si", "Si", "H:mu"),
            [[0.01, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
        )
        peak_img = _img_from_frac(
            "TST",
            0.5,
            -99.55,
            ("Si", "Si", "H:mu"),
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        )
        pro_sym_img = _img_from_frac(
            "PRO",
            1.0,
            -100.0,
            ("Si", "Si", "H:mu"),
            [[0.99, 0.0, 0.0], [0.5, 0.5, 0.5], [0.75, 0.75, 0.75]],
        )
        neb_res = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.45, "image_energies_eV": [-100.0, -99.55, -100.0]},
        )
        document.results[neb_res.id] = neb_res
        promoted = promote_neb_peak_to_transition_state(
            document, neb_res, images=[rea_img, peak_img, pro_sym_img], label="ts_sym"
        )
        # Reorder atoms on promoted seed structure + add 1e-8 fractional noise (~5e-8 Å) to simulate
        # species-grouped vs cell-replicated ordering and 8-decimal Bohr round-trip.
        seed_struct = document.structures[UUID(str(promoted.grouping["seed_structure_id"]))]
        seed_struct.species = ["Si", "H:mu", "Si"]
        seed_struct.fractional_positions = [
            [0.5, 0.5, 0.5],
            [0.5 + 1e-8, 0.5, 0.5],
            [0.0, 0.0, 0.0],
        ]
        saddle = phonon_source_candidate_by_key(document, promoted.source_key)
        assert saddle is not None
        _attach_phonon_result_for_candidate(
            document,
            saddle.key,
            {
                "muon_zpe_total_eV": 0.55,
                "phonon_scope": "muon_only",
                "source_unrelaxed_transition_state": True,
                "source_geometry_fingerprint": saddle.geometry_fingerprint,
            },
            recorded_fingerprint=saddle.geometry_fingerprint,
        )

        sym_summary = evaluate_path_barriers(
            document,
            reactant=cand_a,
            product=cand_a,
            saddle=saddle,
            neb_result=neb_res,
            neb_images=[rea_img, peak_img, pro_sym_img],
        )
        assert sym_summary.geometries_differ is False
        assert sym_summary.neb_peak is not None
        assert sym_summary.neb_peak.quantum_forward_eV == pytest.approx(0.45 + 0.55 - 0.90)
        assert sym_summary.neb_peak.product_zpe_eV == pytest.approx(0.90)
        assert sym_summary.neb_peak.quantum_reverse_eV == pytest.approx(0.45 + 0.55 - 0.90)

        # Non-symmetry-equivalent PRO (wrong distortion sign) must STILL be rejected!
        pro_wrong_img = _img_from_frac(
            "PRO",
            1.0,
            -100.0,
            ("Si", "Si", "H:mu"),
            [[0.01, 0.0, 0.0], [0.5, 0.5, 0.5], [0.75, 0.75, 0.75]],
        )
        bad_sym = evaluate_path_barriers(
            document,
            reactant=cand_a,
            product=cand_a,
            saddle=saddle,
            neb_result=neb_res,
            neb_images=[rea_img, peak_img, pro_wrong_img],
        )
        assert bad_sym.neb_peak is not None
        assert bad_sym.neb_peak.product_zpe_eV is None
        assert bad_sym.neb_peak.quantum_reverse_eV is None

    def test_disk_comparability_requires_param_and_checks_hubbard_u_species_pot_offset_and_omissions(
        self, document: ProjectDocument, tmp_path: Path
    ) -> None:
        from mufinder.services.source_candidates import compare_relaxation_comparability

        site_a = _add_relaxed_source(document, "A", energy=-100.0)
        site_b = _add_relaxed_source(document, "B", energy=-99.5)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_a, cand_b = by_key[str(site_a.id)], by_key[str(site_b.id)]

        def _write_case(name: str, cand, *, param_text: str | None, cell_extra: str = "") -> Path:
            job_dir = tmp_path / name / cand.job.label
            job_dir.mkdir(parents=True, exist_ok=True)
            if param_text is not None:
                (job_dir / f"{cand.job.label}.param").write_text(param_text, encoding="utf-8")
            (job_dir / f"{cand.job.label}.cell").write_text(
                "%BLOCK LATTICE_CART\n"
                "  5.0 0.0 0.0\n"
                "  0.0 5.0 0.0\n"
                "  0.0 0.0 5.0\n"
                "%ENDBLOCK LATTICE_CART\n"
                "%BLOCK POSITIONS_FRAC\n"
                "  Si 0.0 0.0 0.0\n"
                "%ENDBLOCK POSITIONS_FRAC\n"
                "KPOINT_MP_GRID 2 2 2\n"
                f"{cell_extra}\n",
                encoding="utf-8",
            )
            return job_dir

        # 1. .cell-only directories (no .param file and no definition rows) -> comparable=False!
        dirs_cell_only = {
            cand_a.job.id: _write_case("cell_only", cand_a, param_text=None),
            cand_b.job.id: _write_case("cell_only", cand_b, param_text=None),
        }
        res_cell_only = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs_cell_only.get(job.id)
        )
        assert res_cell_only.comparable is False

        base_param = "cut_off_energy : 600 eV\nxc_functional : PBE\n"

        # 2. Differing %BLOCK HUBBARD_U (U = 2.0 vs U = 6.0, and present vs omitted) -> comparable=False!
        u2 = "%BLOCK HUBBARD_U\n  eV\n  Si d: 2.0\n%ENDBLOCK HUBBARD_U"
        u6 = "%BLOCK HUBBARD_U\n  eV\n  Si d: 6.0\n%ENDBLOCK HUBBARD_U"
        dirs_u = {
            cand_a.job.id: _write_case(
                "hubbard_diff", cand_a, param_text=base_param, cell_extra=u2
            ),
            cand_b.job.id: _write_case(
                "hubbard_diff", cand_b, param_text=base_param, cell_extra=u6
            ),
        }
        res_u = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs_u.get(job.id)
        )
        assert res_u.comparable is False
        assert any("hubbard_u" in r for r in res_u.reasons)

        # 3. Differing %BLOCK SPECIES_POT -> comparable=False!
        pot1 = "%BLOCK SPECIES_POT\n  Si Si_00.usp\n%ENDBLOCK SPECIES_POT"
        pot2 = "%BLOCK SPECIES_POT\n  Si NCP\n%ENDBLOCK SPECIES_POT"
        dirs_pot = {
            cand_a.job.id: _write_case("pot_diff", cand_a, param_text=base_param, cell_extra=pot1),
            cand_b.job.id: _write_case("pot_diff", cand_b, param_text=base_param, cell_extra=pot2),
        }
        res_pot = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs_pot.get(job.id)
        )
        assert res_pot.comparable is False
        assert any("species_pot" in r for r in res_pot.reasons)

        # 4. Differing KPOINT_MP_OFFSET -> comparable=False!
        dirs_off = {
            cand_a.job.id: _write_case(
                "off_diff", cand_a, param_text=base_param, cell_extra="KPOINT_MP_OFFSET 0.0 0.0 0.0"
            ),
            cand_b.job.id: _write_case(
                "off_diff",
                cand_b,
                param_text=base_param,
                cell_extra="KPOINT_MP_OFFSET 0.25 0.25 0.25",
            ),
        }
        res_off = compare_relaxation_comparability(
            document, (cand_a, cand_b), output_directory=lambda job: dirs_off.get(job.id)
        )
        assert res_off.comparable is False
        assert any("kpoint_mp_offset" in r for r in res_off.reasons)

        # 5. Partial-disk omission blind spot: 3 candidates with matching definition rows where
        #    cand_a has basis_precision : FINE (omitting cut_off_energy), cand_b has cut_off_energy : 800 eV
        #    (omitting basis_precision), and cand_c has NO disk files -> MUST be caught as comparable=False!
        site_c = _add_relaxed_source(document, "C", energy=-99.2)
        for site in (site_a, site_b, site_c):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        cand_c = next(
            c for c in eligible_quantum_source_candidates(document) if c.key == str(site_c.id)
        )
        dirs_partial = {
            cand_a.job.id: _write_case(
                "partial", cand_a, param_text="basis_precision : FINE\nxc_functional : PBE\n"
            ),
            cand_b.job.id: _write_case(
                "partial", cand_b, param_text="cut_off_energy : 800 eV\nxc_functional : PBE\n"
            ),
        }
        res_partial = compare_relaxation_comparability(
            document,
            (cand_a, cand_b, cand_c),
            output_directory=lambda job: dirs_partial.get(job.id),
        )
        assert res_partial.comparable is False
        assert any("basis_precision" in r or "cut_off_energy" in r for r in res_partial.reasons)

    def test_unrelaxed_transition_state_preserves_host_magnetism_and_supercell_spins(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            eligible_phonon_source_candidates,
            phonon_source_candidate_by_key,
        )
        from mufinder.services.stopping_sites import create_transition_state_site

        host = _host(document)
        ts_rec = create_transition_state_site(document, (0.5, 0.25, 0.25), label="mag_ts")

        # 1. Host atomic_spins without supercell -> preserved with 0.0 on appended positive muon.
        host.properties["atomic_spins"] = [2.0, -2.0]
        cand = phonon_source_candidate_by_key(document, ts_rec.source_key)
        assert isinstance(cand, UnrelaxedTransitionStateSource)
        assert cand.structure.properties.get("atomic_spins") == [2.0, -2.0, 0.0]

        # 2. Host initial_magnetic_moments + 2x1x1 supercell with propagation_vector [0.5, 0, 0].
        host.properties.pop("atomic_spins")
        host.properties["initial_magnetic_moments"] = [1.5, -1.5]
        host.properties["propagation_vector"] = [0.5, 0.0, 0.0]
        ts_sc = create_transition_state_site(
            document,
            (0.5, 0.25, 0.25),
            label="mag_ts_sc",
            supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        cand_sc = next(
            c
            for c in eligible_phonon_source_candidates(
                document, include_unrelaxed_transition_states=True
            )
            if c.key == ts_sc.source_key
        )
        assert isinstance(cand_sc, UnrelaxedTransitionStateSource)
        sc_spins = cand_sc.structure.properties.get("atomic_spins")
        assert isinstance(sc_spins, list)
        assert len(sc_spins) == len(cand_sc.structure.species) == 5
        assert sc_spins[-1] == pytest.approx(0.0)
        # 2x1x1 with k=(0.5, 0, 0) flips sign on the translated image cell.
        assert sorted(round(val, 4) for val in sc_spins[:-1]) == [-1.5, -1.5, 1.5, 1.5]

        # 3. Collinear magnetic_structure without supercell -> preserved with 0.0 on appended muon.
        host.properties.pop("initial_magnetic_moments")
        host.properties.pop("propagation_vector")
        host.properties["magnetic_structure"] = {
            "moments": [{"vector": [0.0, 0.0, 3.0]}, {"vector": [0.0, 0.0, -3.0]}]
        }
        cand_mcif = phonon_source_candidate_by_key(document, ts_rec.source_key)
        assert isinstance(cand_mcif, UnrelaxedTransitionStateSource)
        assert cand_mcif.structure.properties.get("atomic_spins") == [3.0, -3.0, 0.0]

    def test_serialize_quantum_sources_supports_unrelaxed_transition_states_when_opted_in(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.services.source_candidates import serialize_quantum_sources
        from mufinder.services.stopping_sites import create_transition_state_site

        eq_site = _add_relaxed_source(document, "EqA", energy=-100.0)
        ts_rec = create_transition_state_site(document, (0.5, 0.25, 0.25), label="UnrelTS")
        keys = [str(eq_site.id), ts_rec.source_key]

        # Default stays strictly relaxed-only (e.g. Hyperfine Coupling).
        relaxed_only = serialize_quantum_sources(document, keys)
        assert [entry["key"] for entry in relaxed_only] == [str(eq_site.id)]
        assert relaxed_only[0]["source_relaxation_run_id"] is not None

        # Opt-in includes unrelaxed transition states alongside relaxed sources.
        with_unrelaxed = serialize_quantum_sources(
            document, keys, include_unrelaxed_transition_states=True
        )
        assert [entry["key"] for entry in with_unrelaxed] == keys
        unrel_entry = with_unrelaxed[1]
        assert unrel_entry["source_relaxation_run_id"] is None
        assert unrel_entry["source_relaxation_job_id"] is None
        assert unrel_entry["is_unrelaxed_transition_state"] is True
        assert isinstance(unrel_entry["geometry_fingerprint"], str)
        assert unrel_entry["geometry_fingerprint"]
        assert unrel_entry["relaxed_structure_id"] == str(document.project.host_structure_id)

    def test_promoted_neb_peak_on_afm_cof2_supercell_preserves_sublattice_spins_and_fingerprint(
        self,
        document: ProjectDocument,
    ) -> None:
        """Science review P1: promoted spinless .ts peak inherits AFM host spins geometrically."""

        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        # Rutile AFM CoF2 host: Co1 at (0,0,0) (+3), Co2 at (0.5,0.5,0.5) (-3), 4 F atoms (0).
        a_ang, c_ang = 4.695, 3.18
        u = 0.306
        cof2_host = Structure(
            label="CoF2",
            lattice_vectors=[[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, c_ang]],
            species=["Co", "Co", "F", "F", "F", "F"],
            fractional_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [u, u, 0.0],
                [1.0 - u, 1.0 - u, 0.0],
                [0.5 + u, 0.5 - u, 0.5],
                [0.5 - u, 0.5 + u, 0.5],
            ],
            properties={"atomic_spins": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0]},
        )
        document.structures[cof2_host.id] = cof2_host
        document.project.host_structure_id = cof2_host.id

        # Build a 2x1x1 species-grouped CASTEP .ts peak with rigid drift + local distortion.
        super_lat = np.asarray(
            [[2.0 * a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, c_ang]], dtype=float
        )
        drift = np.asarray([0.11, -0.07, 0.04], dtype=float)
        # Species-grouped order intentionally mixes sublattices differently from build_supercell_structure:
        # [Co2_cell1, Co1_cell0, Co2_cell0, Co1_cell1, F x 8, H:mu]
        co_specs = [
            (np.asarray([0.75, 0.5, 0.5]), -3.0),
            (np.asarray([0.0, 0.0, 0.0]), 3.0),
            (np.asarray([0.25, 0.5, 0.5]), -3.0),
            (np.asarray([0.5, 0.0, 0.0]), 3.0),
        ]
        f_fracs = [
            np.asarray([(0.0 + pos[0]) / 2.0, pos[1], pos[2]])
            for pos in cof2_host.fractional_positions[2:]
        ] + [
            np.asarray([(1.0 + pos[0]) / 2.0, pos[1], pos[2]])
            for pos in cof2_host.fractional_positions[2:]
        ]
        # Small local distortion around the muon on one F atom.
        f_fracs[0] = f_fracs[0] + np.asarray([0.004, -0.003, 0.002])
        muon_frac = np.asarray([0.25, 0.0, 0.5])

        peak_species = tuple(["Co"] * 4 + ["F"] * 8 + ["H:mu"])
        peak_fracs = (
            [np.mod(pos + drift, 1.0) for pos, _spin in co_specs]
            + [np.mod(pos + drift, 1.0) for pos in f_fracs]
            + [np.mod(muon_frac + drift, 1.0)]
        )

        def _ts_img(label: str, rc: float, energy: float) -> TransitionStateImage:
            carts = tuple(tuple(float(v) for v in (pos @ super_lat).tolist()) for pos in peak_fracs)
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rc,
                energy=energy,
                lattice_vectors=tuple(tuple(float(v) for v in row) for row in super_lat.tolist()),
                species=peak_species,
                cartesian_positions=carts,
                forces=tuple((0.0, 0.0, 0.0) for _ in peak_species),
            )

        neb_res = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.35, "image_energies_eV": [-200.0, -199.65, -200.0]},
        )
        document.results[neb_res.id] = neb_res
        promoted = promote_neb_peak_to_transition_state(
            document,
            neb_res,
            images=[
                _ts_img("REA", 0.0, -200.0),
                _ts_img("TST", 0.5, -199.65),
                _ts_img("PRO", 1.0, -200.0),
            ],
            label="ts_cof2",
        )
        raw_seed = document.structures[UUID(str(promoted.grouping["seed_structure_id"]))]
        assert "atomic_spins" not in raw_seed.properties

        cand = phonon_source_candidate_by_key(document, promoted.source_key)
        assert isinstance(cand, UnrelaxedTransitionStateSource)
        # Exact atom ordering and geometry fingerprint must stay invariant.
        assert cand.structure.species == raw_seed.species
        assert structure_geometry_fingerprint(cand.structure) == structure_geometry_fingerprint(
            raw_seed
        )
        mapped = cand.structure.properties.get("atomic_spins")
        expected_spins = [-3.0, 3.0, -3.0, 3.0] + [0.0] * 8 + [0.0]
        assert mapped == pytest.approx(expected_spins)

        # Also verify non-zero propagation_vector [0.5, 0, 0] flips the translated cell's Co moments.
        # Use a small drift (< half a-cell) so the nearest-shift alignment stays in cell 0.
        cof2_host.properties["propagation_vector"] = [0.5, 0.0, 0.0]
        cand_k = phonon_source_candidate_by_key(document, promoted.source_key)
        assert isinstance(cand_k, UnrelaxedTransitionStateSource)
        mapped_k = cand_k.structure.properties.get("atomic_spins")
        # Cell 0: Co1 (+3), Co2 (-3); Cell 1 (x+a): Co1' (-3), Co2' (+3).
        expected_k_spins = [3.0, 3.0, -3.0, -3.0] + [0.0] * 8 + [0.0]
        assert mapped_k == pytest.approx(expected_k_spins)

    def test_unrelaxed_ts_handles_split_castep_species_identity_and_supercell_and_spin_precedence(
        self,
        document: ProjectDocument,
    ) -> None:
        """Science review P2: split CASTEP species (Fe:1/Fe:2), malformed spins, and zeroed supercell_asset."""

        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            phonon_source_candidate_by_key,
        )
        from mufinder.services.stopping_sites import create_transition_state_site

        # 1. Split CASTEP species Fe:1 / Fe:2 with identity AND 2x1x1 supercell must not raise KeyError.
        split_host = Structure(
            label="SplitFe",
            lattice_vectors=[[2.87, 0.0, 0.0], [0.0, 2.87, 0.0], [0.0, 0.0, 2.87]],
            species=["Fe:1", "Fe:2"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            properties={"atomic_spins": [2.2, -2.2]},
        )
        document.structures[split_host.id] = split_host
        document.project.host_structure_id = split_host.id

        ts_id = create_transition_state_site(
            document,
            (0.25, 0.25, 0.0),
            label="split_id",
            supercell_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        cand_id = phonon_source_candidate_by_key(document, ts_id.source_key)
        assert isinstance(cand_id, UnrelaxedTransitionStateSource)
        assert cand_id.structure.species == ["Fe:1", "Fe:2", "H:mu"]
        assert cand_id.structure.properties.get("atomic_spins") == pytest.approx([2.2, -2.2, 0.0])

        ts_sc = create_transition_state_site(
            document,
            (0.25, 0.25, 0.0),
            label="split_sc",
            supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        cand_sc = phonon_source_candidate_by_key(document, ts_sc.source_key)
        assert isinstance(cand_sc, UnrelaxedTransitionStateSource)
        assert cand_sc.structure.species.count("Fe:1") == 2
        assert cand_sc.structure.species.count("Fe:2") == 2
        assert cand_sc.structure.species[-1] == "H:mu"
        assert sorted(round(v, 4) for v in cand_sc.structure.properties["atomic_spins"][:-1]) == [
            -2.2,
            -2.2,
            2.2,
            2.2,
        ]

        # Spinless .ts seed with plain "Fe" labels on split-species host still inherits [2.2, -2.2, 0.0].
        plain_seed = Structure(
            label="plain_fe_seed",
            lattice_vectors=[[2.87, 0.0, 0.0], [0.0, 2.87, 0.0], [0.0, 0.0, 2.87]],
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [0.25, 0.25, 0.0]],
            origin="neb_peak",
            properties={},
        )
        document.structures[plain_seed.id] = plain_seed
        ts_plain = create_transition_state_site(
            document,
            (0.25, 0.25, 0.0),
            label="split_plain_seed",
            seed_structure_id=plain_seed.id,
            supercell_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        cand_plain = phonon_source_candidate_by_key(document, ts_plain.source_key)
        assert isinstance(cand_plain, UnrelaxedTransitionStateSource)
        assert cand_plain.structure.properties.get("atomic_spins") == pytest.approx(
            [-2.2, 2.2, 0.0]
        )

        # 2. Wrong-length atomic_spins falls back cleanly to valid initial_magnetic_moments.
        split_host.properties["atomic_spins"] = [9.9]  # malformed length (1 != 2)
        split_host.properties["initial_magnetic_moments"] = [1.8, -1.8]
        cand_fallback = phonon_source_candidate_by_key(document, ts_id.source_key)
        assert isinstance(cand_fallback, UnrelaxedTransitionStateSource)
        assert cand_fallback.structure.properties.get("atomic_spins") == pytest.approx(
            [1.8, -1.8, 0.0]
        )

        # 3. Explicitly zeroed supercell_asset host MUST NOT fall through to magnetic_structure.
        split_host.properties["supercell_asset"] = {"version": 1}
        split_host.properties["atomic_spins"] = [0.0, 0.0]
        split_host.properties.pop("initial_magnetic_moments", None)
        split_host.properties["magnetic_structure"] = {
            "moments": [{"vector": [0.0, 0.0, 3.0]}, {"vector": [0.0, 0.0, -3.0]}]
        }
        cand_zeroed = phonon_source_candidate_by_key(document, ts_id.source_key)
        assert isinstance(cand_zeroed, UnrelaxedTransitionStateSource)
        assert "atomic_spins" not in cand_zeroed.structure.properties

    def test_evaluate_transition_state_hessian_treats_unresolved_geometry_as_unconfirmed(
        self,
        document: ProjectDocument,
    ) -> None:
        """Missing candidate or phonon job yields UNCONFIRMED and never blends later relaxation forces."""

        from mufinder.services.quantum_results import HessianVerdictKind
        from mufinder.services.source_candidates import (
            PhononZpeSource,
            evaluate_transition_state_hessian,
            phonon_source_candidate_by_key,
        )
        from mufinder.services.stopping_sites import create_transition_state_site
        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE

        host = Structure(
            label="Si",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        )
        document.structures[host.id] = host
        document.project.host_structure_id = host.id
        ts_record = create_transition_state_site(document, (0.5, 0.25, 0.25), name="Unresolved TS")
        candidate = phonon_source_candidate_by_key(
            document, ts_record.source_key, include_unrelaxed_transition_states=True
        )
        assert candidate is not None

        # Historical result has two imaginary modes and NO recorded force on result.data.
        result = Result(
            calculation_run_id=uuid4(),
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={
                "phonon_scope": "muon_only",
                "muon_zpe_total_eV": 0.31,
                "muon_zpe_modes": [
                    {"frequency_cm": -420.0, "muon_weight": 0.99},
                    {"frequency_cm": -190.0, "muon_weight": 0.99},
                    {"frequency_cm": 920.0, "muon_weight": 0.99},
                ],
            },
        )

        # 1. Missing candidate -> UNCONFIRMED; later relaxation force 0.50 is NOT blended in.
        missing_cand = evaluate_transition_state_hessian(
            None,
            None,
            None,
            result,
            relaxation_force_eV_per_A=0.50,
            relaxation_force_tol_eV_per_A=0.05,
        )
        assert missing_cand.source_state is PhononZpeSource.UNCONFIRMED
        assert missing_cand.effective_force_eV_per_A is None
        assert missing_cand.verdict.kind is HessianVerdictKind.HIGHER_ORDER_SADDLE

        # 2. Valid candidate but missing phonon_job -> UNCONFIRMED, classified strictly from result.data.
        missing_job = evaluate_transition_state_hessian(
            candidate,
            None,
            None,
            result,
            relaxation_force_eV_per_A=0.50,
            relaxation_force_tol_eV_per_A=0.05,
        )
        assert missing_job.source_state is PhononZpeSource.UNCONFIRMED
        assert missing_job.effective_force_eV_per_A is None
        assert missing_job.verdict.kind is HessianVerdictKind.HIGHER_ORDER_SADDLE

        # 3. Unrelaxed metadata on result.data still classifies as UNRELAXED_ESTIMATE while UNCONFIRMED.
        unrelaxed_result = Result(
            calculation_run_id=uuid4(),
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={**result.data, "source_unrelaxed_transition_state": True},
        )
        unrelaxed_eval = evaluate_transition_state_hessian(None, None, None, unrelaxed_result)
        assert unrelaxed_eval.source_state is PhononZpeSource.UNCONFIRMED
        assert unrelaxed_eval.verdict.kind is HessianVerdictKind.UNRELAXED_ESTIMATE

    def test_find_phonon_job_for_source_key_searches_active_and_historical_definitions(
        self,
        document: ProjectDocument,
    ) -> None:
        """Shared lookup searches the active Quantum Corrections definition first, then historical ones."""

        from datetime import datetime, timedelta, timezone

        from mufinder.services.source_candidates import (
            PHONON_JOB_MAPPING,
            find_phonon_job_for_source_key,
            newest_phonon_results,
        )
        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        source_key = "ts-source-key"

        old_job = Job(
            label="old_hess",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
            status=JobStatus.COMPLETED,
            created_at=base_time,
        )
        old_run = CalculationRun(job_id=old_job.id, status=JobStatus.COMPLETED)
        old_res = Result(
            calculation_run_id=old_run.id,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"muon_zpe_total_eV": 0.25},
            created_at=base_time,
        )
        old_run.result_id = old_res.id

        newer_hist_job = Job(
            label="hist_hess",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
            status=JobStatus.COMPLETED,
            created_at=base_time + timedelta(hours=1),
        )
        newer_hist_run = CalculationRun(job_id=newer_hist_job.id, status=JobStatus.COMPLETED)
        newer_hist_res = Result(
            calculation_run_id=newer_hist_run.id,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"muon_zpe_total_eV": 0.35},
            created_at=base_time + timedelta(hours=1),
        )
        newer_hist_run.result_id = newer_hist_res.id

        for job in (old_job, newer_hist_job):
            document.jobs[job.id] = job
        for run in (old_run, newer_hist_run):
            document.runs[run.id] = run
        for res in (old_res, newer_hist_res):
            document.results[res.id] = res

        old_def = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            created_at=base_time,
            parameters={PHONON_JOB_MAPPING: {source_key: str(old_job.id)}},
        )
        hist_def = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            created_at=base_time + timedelta(hours=1),
            parameters={PHONON_JOB_MAPPING: {source_key: str(newer_hist_job.id)}},
        )
        active_def = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            created_at=base_time + timedelta(hours=2),
            parameters={PHONON_JOB_MAPPING: {}},
        )
        for defn in (old_def, hist_def, active_def):
            document.calculations[defn.id] = defn

        # Active definition lacks source_key -> newer historical definition wins.
        found_def, found_job, found_res = find_phonon_job_for_source_key(
            document, source_key, completed_results=newest_phonon_results(document)
        )
        assert found_def is hist_def
        assert found_job is newer_hist_job
        assert found_res is newer_hist_res

        # Removal guard mode (completed_results=None) also finds the historical job.
        guard_def, guard_job, guard_res = find_phonon_job_for_source_key(document, source_key)
        assert guard_def is hist_def
        assert guard_job is newer_hist_job
        assert guard_res is None

        # Adding a job to the active definition takes precedence over historical definitions.
        active_job = Job(
            label="active_hess",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
            status=JobStatus.COMPLETED,
            created_at=base_time + timedelta(hours=3),
        )
        active_run = CalculationRun(job_id=active_job.id, status=JobStatus.COMPLETED)
        active_res = Result(
            calculation_run_id=active_run.id,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"muon_zpe_total_eV": 0.45},
            created_at=base_time + timedelta(hours=3),
        )
        active_run.result_id = active_res.id
        document.jobs[active_job.id] = active_job
        document.runs[active_run.id] = active_run
        document.results[active_res.id] = active_res
        active_def.parameters[PHONON_JOB_MAPPING][source_key] = str(active_job.id)

        a_def, a_job, a_res = find_phonon_job_for_source_key(
            document, source_key, completed_results=newest_phonon_results(document)
        )
        assert a_def is active_def
        assert a_job is active_job
        assert a_res is active_res

        # Active/running or failed re-run in the active definition is authoritative and must NOT
        # fall through to the superseded historical completed result.
        for status in (JobStatus.ACTIVE, JobStatus.ENDED):
            active_job.status = status
            r_def, r_job, r_res = find_phonon_job_for_source_key(
                document, source_key, completed_results=newest_phonon_results(document)
            )
            assert r_def is active_def
            assert r_job is active_job
            assert r_res is None

    def test_evaluate_transition_state_hessian_rejects_nan_and_negative_force_tolerance(
        self,
    ) -> None:
        """NaN or non-positive relaxation_force_tol_eV_per_A falls back to the positive default."""

        from mufinder.services.quantum_results import HessianVerdictKind
        from mufinder.services.source_candidates import (
            PhononZpeSource,
            QuantumSourceCandidate,
            UnrelaxedTransitionStateSource,
            evaluate_transition_state_hessian,
            structure_geometry_fingerprint,
        )
        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE

        struct = Structure(
            label="ts",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.25, 0.25]],
        )
        site = MuonSite(label="ts", initial_fractional_position=[0.5, 0.25, 0.25])
        fp = structure_geometry_fingerprint(struct)
        cand = UnrelaxedTransitionStateSource(
            key=str(site.id),
            site=site,
            structure=struct,
            charge_state="positive_muon",
            geometry_fingerprint=fp,
        )
        job = Job(
            label="hess",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
            status=JobStatus.COMPLETED,
        )
        result = Result(
            calculation_run_id=uuid4(),
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={
                "phonon_scope": "muon_only",
                "source_geometry_fingerprint": fp,
                "muon_zpe_total_eV": 0.40,
                "muon_zpe_modes": [
                    {"frequency_cm": -380.0, "muon_weight": 0.99},
                    {"frequency_cm": 900.0, "muon_weight": 0.99},
                    {"frequency_cm": 1100.0, "muon_weight": 0.99},
                ],
            },
        )

        for bad_tol in (float("nan"), -0.1, 0.0):
            # Relaxed-style check via QuantumSourceCandidate so force threshold applies.
            run = CalculationRun(
                job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True
            )
            q_cand = QuantumSourceCandidate(
                key=str(site.id),
                site=site,
                run=run,
                job=job,
                structure=struct,
                total_energy_eV=-100.0,
            )
            res = Result(
                calculation_run_id=uuid4(),
                result_type=QUANTUM_PHONON_CALC_TYPE,
                data={**result.data, "source_relaxation_run_id": str(run.id)},
            )
            assessment = evaluate_transition_state_hessian(
                q_cand,
                None,
                job,
                res,
                relaxation_force_eV_per_A=0.20,
                relaxation_force_tol_eV_per_A=bad_tol,
            )
            assert assessment.source_state is PhononZpeSource.CURRENT
            assert assessment.verdict.kind is HessianVerdictKind.NON_STATIONARY_FORCE
            assert cand.geometry_fingerprint == fp

    def test_evaluate_path_barriers_matches_symmetry_equivalent_neb_peak_and_respects_spin_and_history(
        self,
        document: ProjectDocument,
    ) -> None:
        """Symmetry-equivalent NEB peaks reuse shared saddle ZPE, honour spin symmetry, and read historical quantum defs."""

        from datetime import datetime, timedelta, timezone

        import numpy as np

        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.domain.charge_states import muon_relaxation_calc_type
        from mufinder.services.source_candidates import (
            PHONON_JOB_MAPPING,
            QuantumSourceCandidate,
            evaluate_path_barriers,
            phonon_source_candidate_by_key,
            structure_geometry_fingerprint,
        )
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            reconcile_stopping_sites,
        )
        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

        # 1. Collinear AFM host (k=(1/2, 0, 0)) expanded to 2x1x1 supercell (+3 on cell 0, -3 on cell 1).
        host = Structure(
            label="AFMFe",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Fe"],
            fractional_positions=[[0.0, 0.0, 0.0]],
            properties={"atomic_spins": [3.0], "propagation_vector": [0.5, 0.0, 0.0]},
        )
        document.structures[host.id] = host
        document.project.host_structure_id = host.id
        super_lat = [[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]

        def _make_relaxed(
            label: str, muon_frac: list[float], energy_ev: float, charge_state: str
        ) -> tuple[MuonSite, Job, CalculationRun, Structure]:
            struct = Structure(
                label=label,
                origin="muon_relaxation",
                lattice_vectors=super_lat,
                species=["Fe", "Fe", "H:mu"],
                fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], muon_frac],
                parent_structure_id=host.id,
                properties={
                    "atomic_spins": [3.0, -3.0, 1.0 if charge_state == "muonium" else 0.0],
                    "source_workflow_stage": "muon_relaxation",
                },
            )
            document.structures[struct.id] = struct
            job = Job(
                label=f"rel-{label}",
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=muon_relaxation_calc_type(charge_state),
                status=JobStatus.COMPLETED,
            )
            document.jobs[job.id] = job
            run = CalculationRun(
                job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True
            )
            res = Result(
                calculation_run_id=run.id,
                data={"final_energy_eV": energy_ev},
                derived_structure_ids=[struct.id],
            )
            run.result_id = res.id
            document.runs[run.id] = run
            document.results[res.id] = res
            site = MuonSite(
                label=label,
                status="relaxed",
                relaxation_run_id=run.id,
                source_structure_id=host.id,
                total_energy_eV=energy_ev,
            )
            document.sites[site.id] = site
            return site, job, run, struct

        def _add_comparable_relax_def(jobs: list[Job], charge_state: str) -> None:
            from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE

            defn = CalculationDefinition(
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
                parameters={
                    "configuration": {
                        "rows": [
                            {
                                "label": job.label,
                                "charge_state": charge_state,
                                "parameter_values": {"cut_off_energy": 500.0},
                            }
                            for job in jobs
                        ]
                    },
                    "job_ids_by_label": {job.label: str(job.id) for job in jobs},
                },
            )
            document.calculations[defn.id] = defn

        def _make_ts_image(label: str, rxn: float, muon_frac: list[float], energy: float):
            lat = np.asarray(super_lat, dtype=float)
            coords = np.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], muon_frac], dtype=float) @ lat
            return TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rxn,
                energy=energy,
                lattice_vectors=tuple(tuple(float(v) for v in row) for row in super_lat),
                species=("Fe", "Fe", "H:mu"),
                cartesian_positions=tuple(tuple(float(v) for v in row) for row in coords),
                forces=((0.0, 0.0, 0.0),) * 3,
            )

        # Set up muonium endpoints & relaxed TS on the +S subcell (x=0.15), with phonon jobs in a
        # HISTORICAL Quantum Corrections definition while a newer active definition is empty!
        r_site, r_job, r_run, r_struct = _make_relaxed("IS", [0.15, 0.25, 0.5], -100.0, "muonium")
        p_site, p_job, p_run, p_struct = _make_relaxed("FS", [0.15, 0.75, 0.5], -100.0, "muonium")
        ts_rec = create_transition_state_site(
            document,
            (0.30, 0.50, 0.50),
            charge_state="muonium",
            name="Shared Mu TS",
            supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            metadata={"supercell_fractional_position": [0.15, 0.50, 0.50]},
        )
        assert ts_rec.representative_site_id is not None
        ts_site = document.sites[ts_rec.representative_site_id]
        ts_struct = Structure(
            label="TS relaxed",
            origin="muon_relaxation",
            lattice_vectors=super_lat,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.15, 0.50, 0.50]],
            parent_structure_id=host.id,
            properties={
                "atomic_spins": [3.0, -3.0, 1.0],
                "source_workflow_stage": "muon_relaxation",
            },
        )
        document.structures[ts_struct.id] = ts_struct
        ts_job = Job(
            label="rel-ts",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type("muonium"),
            status=JobStatus.COMPLETED,
        )
        document.jobs[ts_job.id] = ts_job
        ts_run = CalculationRun(
            job_id=ts_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        ts_res = Result(
            calculation_run_id=ts_run.id,
            data={"final_energy_eV": -99.7},
            derived_structure_ids=[ts_struct.id],
        )
        ts_run.result_id = ts_res.id
        document.runs[ts_run.id] = ts_run
        document.results[ts_res.id] = ts_res
        ts_site.status = "relaxed"
        ts_site.relaxation_run_id = ts_run.id
        ts_site.total_energy_eV = -99.7
        _add_comparable_relax_def([r_job, p_job, ts_job], "muonium")
        reconcile_stopping_sites(document)

        r_cand = phonon_source_candidate_by_key(document, str(r_site.id))
        p_cand = phonon_source_candidate_by_key(document, str(p_site.id))
        s_cand = phonon_source_candidate_by_key(document, ts_rec.source_key)
        assert isinstance(r_cand, QuantumSourceCandidate)
        assert isinstance(p_cand, QuantumSourceCandidate)
        assert isinstance(s_cand, QuantumSourceCandidate)

        base_time = datetime(2026, 2, 1, tzinfo=timezone.utc)
        hist_map: dict[str, str] = {}
        for cand, zpe, modes in (
            (
                r_cand,
                0.50,
                [
                    {"frequency_cm": 1000.0, "muon_weight": 0.99},
                    {"frequency_cm": 1100.0, "muon_weight": 0.99},
                    {"frequency_cm": 1200.0, "muon_weight": 0.99},
                ],
            ),
            (
                p_cand,
                0.50,
                [
                    {"frequency_cm": 1000.0, "muon_weight": 0.99},
                    {"frequency_cm": 1100.0, "muon_weight": 0.99},
                    {"frequency_cm": 1200.0, "muon_weight": 0.99},
                ],
            ),
            (
                s_cand,
                0.40,
                [
                    {"frequency_cm": -350.0, "muon_weight": 0.99},
                    {"frequency_cm": 1000.0, "muon_weight": 0.99},
                    {"frequency_cm": 1100.0, "muon_weight": 0.99},
                ],
            ),
        ):
            pj = Job(
                label=f"ph-{cand.site.label}",
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                calc_type=QUANTUM_PHONON_CALC_TYPE,
                status=JobStatus.COMPLETED,
                created_at=base_time,
            )
            prun = CalculationRun(job_id=pj.id, status=JobStatus.COMPLETED)
            pres = Result(
                calculation_run_id=prun.id,
                result_type=QUANTUM_PHONON_CALC_TYPE,
                created_at=base_time,
                data={
                    "phonon_scope": "muon_only",
                    "muon_zpe_total_eV": zpe,
                    "muon_zpe_modes": modes,
                    "source_relaxation_run_id": str(cand.run.id),
                    "source_geometry_fingerprint": structure_geometry_fingerprint(cand.structure),
                },
            )
            prun.result_id = pres.id
            document.jobs[pj.id] = pj
            document.runs[prun.id] = prun
            document.results[pres.id] = pres
            hist_map[cand.key] = str(pj.id)

        hist_qdef = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            created_at=base_time,
            parameters={PHONON_JOB_MAPPING: hist_map},
        )
        empty_active_qdef = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            created_at=base_time + timedelta(hours=1),
            parameters={PHONON_JOB_MAPPING: {}},
        )
        document.calculations[hist_qdef.id] = hist_qdef
        document.calculations[empty_active_qdef.id] = empty_active_qdef

        # Case A: NEB peak sits at symmetry-equivalent SAME-SPIN image [0.85, 0.50, 0.50] (-x maps +S to +S).
        # Wait: under (-x, y, z) on Fe at (0, 0, 0) (+3) and (0.5, 0, 0) (-3), (0.15, 0.5, 0.5) -> (0.85, 0.5, 0.5)
        # preserves EVERY Fe spin! So even for muonium (preserve_muon_spin=True), it MUST match!
        same_spin_images = [
            _make_ts_image("REA", 0.0, [0.85, 0.25, 0.50], -100.0),
            _make_ts_image("TST", 0.5, [0.85, 0.50, 0.50], -99.70),
            _make_ts_image("PRO", 1.0, [0.85, 0.75, 0.50], -100.0),
        ]
        summary_same_spin = evaluate_path_barriers(
            document, reactant=r_cand, product=p_cand, saddle=s_cand, neb_images=same_spin_images
        )
        assert summary_same_spin.geometries_differ is False
        assert summary_same_spin.direct_saddle is not None
        # Direct saddle reads historical quantum def: ΔE_eff = 0.30 + 0.40 - 0.50 = 0.20 eV.
        assert summary_same_spin.direct_saddle.quantum_forward_eV == pytest.approx(0.20)
        assert summary_same_spin.direct_saddle.saddle_verdict is not None
        assert summary_same_spin.neb_peak is not None
        assert summary_same_spin.neb_peak.quantum_forward_eV == pytest.approx(0.20)
        assert summary_same_spin.neb_peak.saddle_verdict is not None

        # Case A': the same band from cells whose host drifted rigidly against the pristine host
        # the saddle was relaxed in. Each structure's drift is taken out before comparing.
        for drift_ang in (0.01, 0.2):
            shift = drift_ang * np.array([0.31, -0.57, 0.76]) / np.linalg.norm([0.31, -0.57, 0.76])
            drifted_images = [
                replace(
                    image,
                    cartesian_positions=tuple(
                        tuple(float(v) for v in np.asarray(row) + shift)
                        for row in image.cartesian_positions
                    ),
                )
                for image in same_spin_images
            ]
            summary_drifted = evaluate_path_barriers(
                document, reactant=r_cand, product=p_cand, saddle=s_cand, neb_images=drifted_images
            )
            assert summary_drifted.geometries_differ is False, drift_ang
            assert summary_drifted.neb_peak is not None
            assert summary_drifted.neb_peak.quantum_forward_eV == pytest.approx(0.20), drift_ang
            assert summary_drifted.neb_peak.saddle_verdict is not None, drift_ang

        # Case B: NEB peak sits on OPPOSITE-SPIN subcell [0.65, 0.50, 0.50] (only related by spin-flipping
        # +0.5 subcell translation). For muonium (preserve_muon_spin=True), this MUST NOT match!
        opp_spin_images = [
            _make_ts_image("REA", 0.0, [0.65, 0.25, 0.50], -100.0),
            _make_ts_image("TST", 0.5, [0.65, 0.50, 0.50], -99.70),
            _make_ts_image("PRO", 1.0, [0.65, 0.75, 0.50], -100.0),
        ]
        summary_opp_spin_mu = evaluate_path_barriers(
            document, reactant=r_cand, product=p_cand, saddle=s_cand, neb_images=opp_spin_images
        )
        assert summary_opp_spin_mu.geometries_differ is True
        assert summary_opp_spin_mu.neb_peak is not None
        assert summary_opp_spin_mu.neb_peak.quantum_forward_eV is None

        # Case C: Same opposite-spin peak for positive_muon (preserve_muon_spin=False): global spin flip
        # IS symmetry-equivalent, so geometries_differ must be False!
        for j in (r_job, p_job, ts_job):
            j.calc_type = muon_relaxation_calc_type("positive_muon")
        summary_opp_spin_pos = evaluate_path_barriers(
            document, reactant=r_cand, product=p_cand, saddle=s_cand, neb_images=opp_spin_images
        )
        assert summary_opp_spin_pos.geometries_differ is False
        assert summary_opp_spin_pos.neb_peak is not None
        assert summary_opp_spin_pos.neb_peak.quantum_forward_eV == pytest.approx(0.20)

    def test_marking_invalid_hops_replaces_only_an_add_hops_reason(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.enums import WorkflowStage
        from mufinder.domain.models import CalculationDefinition
        from mufinder.services.source_candidates import (
            ENERGY_BARRIERS_FORM_STATE_KEY,
            invalid_hop_reason,
            mark_invalid_hops,
        )
        from mufinder.workflow.energy_barriers import TRANSITION_STATE_SEARCH_SET_CALC_TYPE

        reclassified = "The initial endpoint was reclassified as a transition state."
        sources = [
            {"key": "a"},
            {"key": "b", "stale_reason": "Not listed by Add hops: an earlier reason."},
            {"key": "c", "stale_reason": reclassified},
            {"key": "d"},
            # A reason an earlier version of Add hops set.
            {"key": "e", "stale_reason": "Not regenerated: under crystal symmetry, an old reason."},
            "not a row",
        ]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {"generated_sources": sources}
        # A copy of the hop in a stored transition-state-search definition is marked too, so
        # reading the merged sources back cannot lose the reason.
        copy = {"key": "a"}
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            parameters={"configuration": {"sources": [copy]}},
        )
        document.calculations[definition.id] = definition
        reason = invalid_hop_reason((True, False), "spin-preserving symmetry")
        assert reason == (
            "Not listed by Add hops: this hop is not valid under spin-preserving symmetry. "
            "Its final position is not a symmetry image of the relaxed final site. Relax a muon "
            "at that position separately and add the hop to it."
        )

        mark_invalid_hops(document, {"a": reason, "b": reason, "c": reason})

        assert [source.get("stale_reason") for source in sources[:4]] == [
            reason,
            reason,
            reclassified,
            None,
        ]
        assert copy["stale_reason"] == reason

        assert (
            next(
                source
                for source in energy_barrier_generated_sources(document)
                if source["key"] == "a"
            )["stale_reason"]
            == reason
        )

        # A valid hop's flag goes from every copy; a reclassification's stays.
        assert mark_invalid_hops(document, {}, ["a", "c", "e"]) is True
        assert "stale_reason" not in sources[0]
        assert "stale_reason" not in sources[4]
        assert "stale_reason" not in copy
        assert sources[2]["stale_reason"] == reclassified

    @pytest.mark.parametrize(
        ("reachable", "detail"),
        [
            (
                (False, False),
                "Its initial and final positions are not symmetry images of the relaxed sites. "
                "Relax a muon at each of those positions separately and add the hop between them.",
            ),
            (
                (False, True),
                "Its initial position is not a symmetry image of the relaxed initial site. "
                "Relax a muon at that position separately and add the hop from it.",
            ),
        ],
    )
    def test_an_invalid_hop_reason_says_which_ends_and_reads_on_its_own(
        self, reachable: tuple[bool, bool], detail: str
    ) -> None:
        from mufinder.services.source_candidates import (
            invalid_hop_explanation,
            invalid_hop_reason,
        )

        reason = invalid_hop_reason(reachable, "spin-preserving symmetry")

        assert reason == (
            f"Not listed by Add hops: this hop is not valid under spin-preserving symmetry. {detail}"
        )
        # Away from Add hops, such as in Choose…, the reason reads as a sentence on the hop.
        assert invalid_hop_explanation(reason) == (
            f"This hop is not valid under spin-preserving symmetry. {detail}"
        )
        assert invalid_hop_explanation("The initial endpoint was reclassified.") == ""

    def test_evaluate_path_barriers_words_an_excluded_zpe_as_the_page_and_keeps_its_values(
        self,
        document: ProjectDocument,
    ) -> None:
        from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
        from mufinder.services.source_candidates import (
            evaluate_path_barriers,
            structure_geometry_fingerprint,
        )

        site_is = _add_relaxed_source(document, "IS", energy=-100.0, muon=(0.25, 0.25, 0.25))
        site_fs = _add_relaxed_source(document, "FS", energy=-100.0, muon=(0.75, 0.25, 0.25))
        site_ts = _add_relaxed_source(document, "TS", energy=-99.60, muon=(0.50, 0.25, 0.25))
        for site in (site_is, site_fs, site_ts):
            _attach_relaxation_definition_row(
                document, site, document.jobs[relaxation_job_id(document, site)]
            )
        set_site_kind_for_charge(site_ts, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
        by_key = {cand.key: cand for cand in eligible_quantum_source_candidates(document)}
        cand_is, cand_fs, cand_ts = (by_key[str(s.id)] for s in (site_is, site_fs, site_ts))
        eq_modes = [
            {"mode_index": i, "frequency_cm": f} for i, f in ((1, 1200.0), (2, 1400.0), (3, 1600.0))
        ]
        for cand, zpe, modes in (
            (cand_is, 0.90, eq_modes),
            (cand_fs, 0.90, eq_modes),
            (
                cand_ts,
                0.55,
                [
                    {"mode_index": i, "frequency_cm": f}
                    for i, f in ((1, -420.0), (2, 1520.0), (3, 1910.0))
                ],
            ),
        ):
            _attach_phonon_result_for_candidate(
                document,
                cand.key,
                {"muon_zpe_total_eV": zpe, "phonon_scope": "muon_only", "muon_zpe_modes": modes},
                recorded_run_id=str(cand.run.id),
                recorded_fingerprint=structure_geometry_fingerprint(cand.structure),
            )

        def _notes_and_values():
            direct = evaluate_path_barriers(
                document, reactant=cand_is, product=cand_fs, saddle=cand_ts
            ).direct_saddle
            assert direct is not None
            return direct.provenance_notes, (direct.quantum_forward_eV, direct.quantum_reverse_eV)

        # A pre-screen's ZPE still enters the sum, with no note of its own.
        notes, unchecked_values = _notes_and_values()
        assert unchecked_values[0] == pytest.approx(0.40 + 0.55 - 0.90)
        assert not any("pre-screen" in note.lower() for note in notes)

        relax_data = {
            cand.key: document.results[cand.run.result_id].data
            for cand in (cand_is, cand_fs, cand_ts)
        }
        for data in relax_data.values():
            data["unconstrained_muon_force_eV_per_A"] = 0.01
        _notes, checked_values = _notes_and_values()
        assert checked_values == pytest.approx(unchecked_values)

        # An excluded ZPE names the Hessian in the page's words and claims no saddle order.
        ts_data = relax_data[cand_ts.key]
        ts_data["unconstrained_muon_force_eV_per_A"] = 0.25
        notes, values = _notes_and_values()
        assert values[0] is None
        assert (
            "Transition-state ZPE was excluded: its Hessian reads Pre-screen: 1 unstable mode "
            "with the host fixed ⚠ (|F_μ| over tolerance)."
        ) in notes
        assert not any(_SADDLE_ORDER_CLAIM.search(note) for note in notes)

    @pytest.mark.parametrize("tied", [False, True])
    def test_conflicting_saved_relaxation_outputs(
        self, document: ProjectDocument, tied: bool
    ) -> None:
        definition = _relaxation_definition(
            document,
            [
                {"label": "old"},
                {"label": "new", "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]},
            ],
        )
        old, old_run = _completed_relaxation(document, label="old", definition=definition)
        new, new_run = _completed_relaxation(document, label="new", definition=definition)
        old.created_at = _T0
        new.created_at = _T0 if tied else _T0 + timedelta(minutes=1)
        old.completed_at = new.created_at
        filename = "files/shared/seed.castep"
        document.results[old_run.result_id].output_files = [filename]
        document.results[new_run.result_id].output_files = [str(document.project_root / filename)]
        service = ProjectService()
        service.save_project(document)
        document = service.load_project(document.project_root)
        runs = {run.job_id: run for run in document.runs.values()}
        sources = completed_muon_relaxation_sources(
            document,
            [
                (job.label, POSITIVE_MUON_CHARGE_STATE, None, job)
                for job in (document.jobs[new.id], document.jobs[old.id])
            ],
            run_for_job=runs.get,
            total_energy_for_job=lambda _: -1.0,
        )
        assert [source.job_label for source in sources] == ([] if tied else ["new"])
        if not tied:
            assert sources[0].folded_fractional_position == (0.5, 0.5, 0.5)
        assert any(str(Path(filename)) in warning for warning in document.integrity_warnings)
        service.save_project(document)
