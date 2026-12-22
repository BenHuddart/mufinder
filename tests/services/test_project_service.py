"""Tests for project lifecycle, integrity, and generation orchestration."""

from __future__ import annotations

import copy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
from uuid import UUID, uuid4

import pytest
from ase import Atoms
from ase.io import write as ase_write

from mufinder.services.job_monitoring import job_status_word
from mufinder.services.job_paths import definition_output_directory
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CONVERGED_DEFAULT_METHOD,
    CalculationDefinition,
    CalculationRun,
    ComparisonTable,
    Job,
    PROJECT_SCHEMA_VERSION,
    MuonSite,
    ProvenanceRecord,
    Result,
    Structure,
    utc_now,
)
from mufinder.castep_io.types import ValueWithUnit
from mufinder.persistence.codec import to_jsonable
from mufinder.persistence.json_store import ProjectStore
from mufinder.persistence.migration_save import JOURNAL_NAME
from mufinder.persistence.migrations import RETIRED_UI_STATE_KEYS, legacy_job_state
from mufinder.science.magnetic_structure import magnetic_model_for_host
from mufinder.science.site_generation import SiteGenerationError
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.journal import build_journal, render_journal_text
from mufinder.services.magnetic_field_results import (
    MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE,
    MAGNETIC_FIELD_PAGE_OWNER,
    MAGNETIC_FIELD_RESULT_TYPE,
    NUCLEAR_RELAXATION_RESULT_TYPE,
    attach_magnetic_field_results,
    magnetic_field_results,
)
from mufinder.services.project_summary import magnetic_fields_complete
from mufinder.services.project_service import (
    ProjectService,
    SiteHostMismatch,
    StructureHostMismatch,
    UnsavedChanges,
    WorkflowSupercellSelection,
    active_definition,
    HostWork,
    active_host_entry,
    definitions_for_stage,
    job_for_mapping_key,
)
from tests.support.castep_output import SHIELDING_WARNING
from tests.support.energy_barriers import seed_energy_barriers_document
from tests.support.jobs import make_job
from tests.support.magnetic_fields import collinear_waves_model
from tests.support.muon_sites import (
    MUONIUM_RELAXATION_CALC_TYPE,
    ClusterSpec,
    add_relaxed_muon_site,
    bind_muon_relaxation_row,
    clustered_workspace,
    pin_workspace,
    relaxation_job_id,
    with_one_cluster,
)
from tests.support.structures import (
    add_relaxed_host,
    magnetic_silicon_oxide_host,
    silicon_oxide_host,
)


def _document_with_host(tmp_path: Path, name: str = "project"):
    """Return ``(service, document, host)`` with an imported O-Si-O host active."""

    service = ProjectService()
    document = service.create_project(tmp_path / f"{name}.mufinder", name)
    host = silicon_oxide_host(origin="imported")
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    return service, document, host


def _bind_jobs(doc, stage: WorkflowStage, mapping: dict[str, Job]) -> None:
    """Add a ``stage`` definition whose ``job_ids_by_label`` binds each key to its job."""

    definition = CalculationDefinition(
        workflow_stage=stage,
        calc_type="definition",
        parameters={"job_ids_by_label": {key: str(job.id) for key, job in mapping.items()}},
    )
    doc.calculations[definition.id] = definition


class TestProjectServiceGenerationJobsAndSupercells:
    def test_create_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "roundtrip.mufinder"

        doc = service.create_project(root, "Roundtrip")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.ui_state["muon_generation_form"] = {"method": "random", "random": {"count": 5}}

        generated = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "count": 5,
                "min_muon_muon": 0.8,
                "min_muon_atom": 0.8,
                "max_attempts": 30000,
                "seed": "13",
            },
        )
        assert len(generated) == 5
        assert {site.status for site in generated} == {"generated"}

        service.save_project(doc)

        loaded = service.load_project(root)
        assert loaded.project.name == "Roundtrip"
        assert len(loaded.structures) == 1
        assert len(loaded.sites) == 5
        assert len(loaded.provenance) >= 1
        assert loaded.ui_state["muon_generation_form"]["method"] == "random"

    def test_manual_generation_cartesian_conversion(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "manual.mufinder", "Manual")
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        sites = service.generate_candidate_sites(
            doc,
            method="manual",
            parameters={"coord_system": "cartesian", "x": 2.0, "y": 3.0, "z": 4.0},
        )
        site = sites[0]
        assert site.status == "generated"
        assert site.initial_fractional_position == pytest.approx([0.2, 0.3, 0.4])
        assert site.initial_cartesian_position == pytest.approx([2.0, 3.0, 4.0])

    def test_random_generation_by_target_count_estimates_spacing(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "random_count.mufinder", "RandomCount")
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "selection_mode": "count",
                "count": 3,
                "min_muon_atom": 0.8,
                "max_attempts": 50000,
                "seed": "7",
                "include_symmetry_equivalents": False,
            },
        )

        assert len(sites) == 3
        assert sites[0].properties["selection_mode"] == "count"
        assert sites[0].properties["target_count"] == 3
        assert sites[0].properties["estimated_min_muon_muon"] > 0.0
        assert sites[0].properties["min_muon_muon"] > 0.0

    def test_candidate_numbering_is_scoped_to_label_prefix(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "prefix_numbering.mufinder", "PrefixNumbering")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        for index in range(1, 5):
            doc.sites[uuid4()] = MuonSite(
                label=f"UEP Cluster {index}",
                status="generated",
                generation_method="uep_cluster",
            )

        random_sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "selection_mode": "count",
                "count": 2,
                "min_muon_atom": 0.8,
                "max_attempts": 50000,
                "seed": "7",
                "include_symmetry_equivalents": False,
            },
        )

        assert [site.label for site in random_sites] == ["Random Site 1", "Random Site 2"]

        more_random_sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "selection_mode": "count",
                "count": 1,
                "min_muon_atom": 0.8,
                "max_attempts": 50000,
                "seed": "11",
                "include_symmetry_equivalents": False,
            },
        )

        assert [site.label for site in more_random_sites] == ["Random Site 3"]

    def test_random_generation_reports_project_service_progress(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "random_progress.mufinder", "RandomProgress")
        service.add_structure(doc, silicon_oxide_host())
        updates: list[tuple[int, int]] = []

        sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "selection_mode": "count",
                "count": 2,
                "min_muon_atom": 0.8,
                "max_attempts": 50000,
                "seed": "7",
                "include_symmetry_equivalents": False,
            },
            progress_callback=lambda completed, total: updates.append((completed, total)),
        )

        assert len(sites) == 2
        assert updates[0] == (0, 2)
        assert updates[-1] == (2, 2)

    def test_random_generation_by_separation_fills_until_attempt_limit(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "random_spacing.mufinder", "RandomSpacing")
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "selection_mode": "separation",
                "min_muon_muon": 2.0,
                "min_muon_atom": 0.8,
                "max_attempts": 1000,
                "seed": "11",
                "include_symmetry_equivalents": False,
            },
        )

        assert len(sites) > 0
        assert all(site.properties["selection_mode"] == "separation" for site in sites)
        assert all(site.properties["min_muon_muon"] == pytest.approx(2.0) for site in sites)

    def test_attached_element_generation_uses_muons_per_atom(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "attached_element.mufinder", "AttachedElement")
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        sites = service.generate_candidate_sites(
            doc,
            method="near_element",
            parameters={
                "element": "O",
                "muons_per_atom": 2,
                "bond_distance": 1.0,
                "min_muon_atom": 0.6,
            },
        )

        assert len(sites) == 4
        assert all(site.generation_method == "near_element" for site in sites)
        assert all(site.properties["target_element"] == "O" for site in sites)
        assert all(site.properties["strategy"] == "attached" for site in sites)
        assert all(site.properties["muons_per_atom"] == 2 for site in sites)
        assert all("min_muon_muon" not in site.properties for site in sites)

    def test_uep_cluster_generation_creates_sites_and_rejects_duplicates(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "uep_cluster_generation.mufinder", "UEPClusterGeneration"
        )
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        selection = {
            "source_key": "job-1:cluster:1:cluster:0",
            "label": "UEP Cluster 1",
            "generation_method": "uep_cluster",
            "source_structure_id": str(host.id),
            "fractional_position": [0.1, 0.2, 0.3],
            "cartesian_position": [1.0, 2.0, 3.0],
            "properties": {
                "source_job_label": "uep_row_1",
                "source_job_id": "job-1",
                "cluster_index": 1,
                "cluster_size": 2,
                "representative_index": 0,
                "member_index": 0,
                "selection_kind": "cluster",
                "classification": "minimum",
                "classical_energy_ev": -0.7,
                "zero_point_energy_ev": 0.2,
                "total_energy_ev": -0.5,
                "clustering_method": "hier",
            },
        }

        sites = service.generate_candidate_sites(
            doc, method="uep_clusters", parameters={"selections": [selection]}
        )

        assert len(sites) == 1
        site = sites[0]
        assert site.generation_method == "uep_cluster"
        assert site.source_structure_id == host.id
        assert site.initial_fractional_position == pytest.approx([0.1, 0.2, 0.3])
        assert site.properties["uep_source_key"] == "job-1:cluster:1:cluster:0"
        assert site.properties["classification"] == "minimum"

        with pytest.raises(SiteGenerationError, match="already present"):
            service.generate_candidate_sites(
                doc, method="uep_clusters", parameters={"selections": [selection]}
            )

    def test_uep_cluster_generation_creates_one_site_per_selection(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "uep_cluster_multi_generation.mufinder", "UEPClusterMultiGeneration"
        )
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        selections = [
            {
                "source_key": f"job-1:cluster:{index}:cluster:{index - 1}",
                "label": f"UEP Cluster {index}",
                "generation_method": "uep_cluster",
                "source_structure_id": str(host.id),
                "fractional_position": [0.1 * index, 0.2, 0.3],
                "cartesian_position": [float(index), 2.0, 3.0],
                "properties": {
                    "source_job_label": "uep_row_1",
                    "source_job_id": "job-1",
                    "cluster_index": index,
                    "cluster_size": index + 1,
                    "representative_index": index - 1,
                    "member_index": index - 1,
                    "selection_kind": "cluster",
                    "classification": "minimum",
                    "classical_energy_ev": -0.7 - index,
                    "clustering_method": "hier",
                },
            }
            for index in (1, 2, 3)
        ]

        sites = service.generate_candidate_sites(
            doc, method="uep_clusters", parameters={"selections": selections}
        )

        assert len(sites) == 3
        assert len(doc.sites) == 3
        assert [site.properties["uep_source_key"] for site in sites] == [
            "job-1:cluster:1:cluster:0",
            "job-1:cluster:2:cluster:1",
            "job-1:cluster:3:cluster:2",
        ]
        assert [site.label for site in sites] == ["UEP Cluster 1", "UEP Cluster 2", "UEP Cluster 3"]
        assert [site.initial_fractional_position[0] for site in sites] == pytest.approx(
            [0.1, 0.2, 0.3]
        )

    def test_manual_generation_wraps_fractional_coordinates(self, tmp_path: Path) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        sites = service.generate_candidate_sites(
            doc,
            method="manual",
            parameters={"coord_system": "fractional", "x": 1.25, "y": -0.25, "z": 0.5},
        )

        assert sites[0].initial_fractional_position == pytest.approx([0.25, 0.75, 0.5])
        assert sites[0].properties["coordinate_system"] == "fractional"

    @pytest.mark.parametrize(
        ("mode_parameters", "expected_mode"),
        [
            ({"selection_mode": "distance", "count": 1}, "separation"),
            ({"mode": "number", "count": 1}, "count"),
            ({"count": 1}, "count"),
            ({}, "separation"),
        ],
        ids=["distance-alias", "number-alias", "count-implies-count", "default-separation"],
    )
    def test_random_generation_resolves_selection_mode_aliases(
        self, tmp_path: Path, mode_parameters: dict[str, object], expected_mode: str
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                **mode_parameters,
                "min_muon_muon": 2.0,
                "min_muon_atom": 0.8,
                "max_attempts": 500,
                "seed": "12",
                "include_symmetry_equivalents": False,
            },
        )

        assert sites
        assert {site.properties["selection_mode"] for site in sites} == {expected_mode}

    @pytest.mark.parametrize("seed", [None, "   "], ids=["absent", "blank"])
    def test_random_generation_treats_a_blank_seed_as_unseeded(
        self, tmp_path: Path, seed: object
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        sites = service.generate_candidate_sites(
            doc,
            method="random",
            parameters={
                "count": 1,
                "min_muon_atom": 0.8,
                "seed": seed,
                "include_symmetry_equivalents": False,
            },
        )

        assert len(sites) == 1

    def test_random_generation_rejects_a_non_integer_seed(self, tmp_path: Path) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        with pytest.raises(SiteGenerationError, match="seed must be an integer"):
            service.generate_candidate_sites(
                doc, method="random", parameters={"count": 1, "seed": "abc"}
            )

    def test_generation_rejects_an_unknown_method(self, tmp_path: Path) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        with pytest.raises(SiteGenerationError, match="Unknown generation method"):
            service.generate_candidate_sites(doc, method="bogus", parameters={})

    @pytest.mark.parametrize(
        ("selections", "message"),
        [
            ([], "one or more UEP sites"),
            ([{"fractional_position": [0.1, 0.2]}], "missing valid coordinates"),
        ],
        ids=["no-selection", "missing-coordinates"],
    )
    def test_uep_cluster_generation_rejects_unusable_selections(
        self, tmp_path: Path, selections: list[object], message: str
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        with pytest.raises(SiteGenerationError, match=message):
            service.generate_candidate_sites(
                doc, method="uep_clusters", parameters={"selections": selections}
            )

    def test_uep_cluster_generation_creates_member_sites(self, tmp_path: Path) -> None:
        service, doc, host = _document_with_host(tmp_path)

        sites = service.generate_candidate_sites(
            doc,
            method="uep_clusters",
            parameters={
                "selections": [
                    {
                        "fractional_position": [0.3, 0.3, 0.3],
                        "cartesian_position": [3.0, 3.0, 3.0],
                        "source_key": "key-a",
                        "properties": {"selection_kind": "member"},
                    }
                ]
            },
        )

        assert len(sites) == 1
        site = sites[0]
        assert site.generation_method == "uep_cluster_member"
        assert site.label == "UEP Cluster Member 1"
        assert site.source_structure_id == host.id
        assert site.properties["uep_source_key"] == "key-a"
        assert site.initial_fractional_position == pytest.approx([0.3, 0.3, 0.3])

    def test_uep_cluster_generation_treats_a_site_at_the_same_position_as_a_duplicate(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        existing = MuonSite(
            label="member",
            status="generated",
            generation_method="uep_cluster_member",
            initial_fractional_position=[0.4, 0.4, 0.4],
            source_structure_id=host.id,
        )
        doc.sites[existing.id] = existing

        def _selection(source_key: str, fractional: list[float]) -> dict[str, object]:
            return {
                "source_key": source_key,
                "fractional_position": fractional,
                "cartesian_position": [4.0, 4.0, 4.0],
            }

        # A new source key at an occupied position (modulo the lattice) is still a duplicate.
        with pytest.raises(SiteGenerationError, match="already present"):
            service.generate_candidate_sites(
                doc,
                method="uep_clusters",
                parameters={"selections": [_selection("new-key", [1.4, 0.4, -0.6])]},
            )

        sites = service.generate_candidate_sites(
            doc,
            method="uep_clusters",
            parameters={"selections": [_selection("new-key", [0.9, 0.1, 0.2])]},
        )
        assert [site.properties["uep_source_key"] for site in sites] == ["new-key"]

    def test_remove_candidate_sites_only_deletes_generated_sites(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "remove_candidates.mufinder", "RemoveCandidates")
        candidate = MuonSite(label="Candidate", status="generated")
        relaxed = MuonSite(label="Relaxed", status="relaxed")
        doc.sites[candidate.id] = candidate
        doc.sites[relaxed.id] = relaxed

        removed = service.remove_candidate_sites(doc, [candidate.id, relaxed.id, uuid4()])

        assert [site.id for site in removed] == [candidate.id]
        assert candidate.id not in doc.sites
        assert relaxed.id in doc.sites
        assert doc.provenance[-1].action == "delete_candidates"
        assert doc.provenance[-1].input_entity_ids == [candidate.id]

    def test_cluster_candidate_positions_updates_selected_sites_to_anchor_orbit(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "cluster_candidates.mufinder", "ClusterCandidates")
        host = Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(doc, host)
        site = MuonSite(
            label="Candidate",
            status="generated",
            initial_fractional_position=[0.1, 0.2, 0.3],
            initial_cartesian_position=[0.5, 1.0, 1.5],
        )
        doc.sites[site.id] = site

        updated = service.cluster_candidate_positions(
            doc,
            [site.id],
            anchor_fractional=[0.9, 0.8, 0.7],
        )

        assert updated == [site]
        assert site.initial_fractional_position == pytest.approx([0.9, 0.8, 0.7])
        assert site.initial_cartesian_position == pytest.approx([4.5, 4.0, 3.5])
        assert doc.provenance[-1].action == "cluster_candidate_positions"
        assert doc.provenance[-1].parameters["anchor_fractional"] == pytest.approx([0.9, 0.8, 0.7])

    def test_cluster_candidate_positions_does_not_rewrite_staged_sites(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "cluster_staged_candidates.mufinder", "ClusterStagedCandidates"
        )
        host = Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(doc, host)
        generated = MuonSite(
            label="Generated",
            status="generated",
            initial_fractional_position=[0.1, 0.2, 0.3],
        )
        staged = MuonSite(
            label="Staged",
            status="staged",
            initial_fractional_position=[0.2, 0.3, 0.4],
        )
        doc.sites[generated.id] = generated
        doc.sites[staged.id] = staged

        updated = service.cluster_candidate_positions(
            doc,
            [generated.id, staged.id],
            anchor_fractional=[0.9, 0.8, 0.7],
        )

        assert updated == [generated]
        assert generated.initial_fractional_position == pytest.approx([0.9, 0.8, 0.7])
        assert staged.initial_fractional_position == pytest.approx([0.2, 0.3, 0.4])
        assert doc.provenance[-1].parameters["site_labels"] == ["Generated"]

    def test_cluster_candidate_positions_rejects_unusable_requests(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "cluster_guard.mufinder", "ClusterGuard")
        with pytest.raises(SiteGenerationError, match="Select a host structure"):
            service.cluster_candidate_positions(doc, [uuid4()], anchor_fractional=[0.0, 0.0, 0.0])

        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        with pytest.raises(SiteGenerationError, match="Select one or more"):
            service.cluster_candidate_positions(doc, [], anchor_fractional=[0.0, 0.0, 0.0])
        with pytest.raises(SiteGenerationError, match="three-component"):
            service.cluster_candidate_positions(doc, [uuid4()], anchor_fractional=[0.0, 0.0])
        with pytest.raises(SiteGenerationError, match="did not contain any generated"):
            service.cluster_candidate_positions(doc, [uuid4()], anchor_fractional=[0.1, 0.1, 0.1])

    def test_stage_generated_sites_allows_already_staged_sites(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "stage_sites.mufinder", "StageSites")
        generated = MuonSite(label="Generated", status="generated")
        staged = MuonSite(label="Staged", status="staged")
        relaxed = MuonSite(label="Relaxed", status="relaxed")
        doc.sites[generated.id] = generated
        doc.sites[staged.id] = staged
        doc.sites[relaxed.id] = relaxed

        staged_sites = service.stage_generated_sites(doc, [generated.id, staged.id, relaxed.id])

        assert [site.id for site in staged_sites] == [generated.id, staged.id]
        assert generated.status == "staged"
        assert staged.status == "staged"
        assert relaxed.status == "relaxed"

    def test_stage_generated_sites_without_stageable_sites_changes_nothing(
        self, tmp_path: Path
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        relaxed = MuonSite(label="R", status="relaxed", source_structure_id=host.id)
        doc.sites[relaxed.id] = relaxed
        before = len(doc.provenance)

        staged = service.stage_generated_sites(doc, [relaxed.id, uuid4()])

        assert staged == []
        assert relaxed.status == "relaxed"
        assert len(doc.provenance) == before

    def test_integrity_validation_detects_missing_references(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "integrity.mufinder", "Integrity")

        ghost_site = MuonSite(label="Ghost", relaxation_run_id=None)
        doc.sites[ghost_site.id] = ghost_site

        run = CalculationRun()
        run.result_id = Result().id
        doc.runs[run.id] = run

        issues = service.validate_document(doc)
        assert any("references missing result" in issue for issue in issues)

    def test_integrity_validation_reports_every_dangling_reference_and_blocks_save(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "validate.mufinder", "Validate")
        doc.project.host_structure_id = uuid4()

        broken_asset = Structure(
            label="BadAsset",
            lattice_vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
            properties={
                "supercell_asset": {
                    "matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "owner_workflow_stage": WorkflowStage.CONVERGENCE_CUTOFF.value,
                    "source_asset_structure_id": str(uuid4()),
                }
            },
        )
        doc.structures[broken_asset.id] = broken_asset
        calc = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source",
            input_structure_ids=[uuid4()],
        )
        doc.calculations[calc.id] = calc
        run = CalculationRun(definition_id=uuid4(), job_id=uuid4(), result_id=uuid4())
        doc.runs[run.id] = run
        result = Result(calculation_run_id=uuid4(), derived_structure_ids=[uuid4()])
        doc.results[result.id] = result
        site = MuonSite(label="S", source_structure_id=uuid4(), relaxation_run_id=uuid4())
        doc.sites[site.id] = site
        table = ComparisonTable(
            label="T", experimental_structure_id=uuid4(), dft_structure_ids=[uuid4()]
        )
        doc.comparison_tables[table.id] = table

        joined = "\n".join(service.validate_document(doc))

        for fragment in (
            "host_structure_id does not reference a known structure",
            "missing parent_structure_id",
            "references missing source asset",
            "references missing structures",
            "references missing calculation definition",
            "references missing job",
            "references missing result",
            "references missing calculation run",
            "references missing derived structures",
            "references missing structure",
            "references missing run",
            "references missing experimental structure",
            "references missing DFT structures",
        ):
            assert fragment in joined
        with pytest.raises(ValueError, match="integrity check failed"):
            service.save_project(doc)

    def test_job_transition_rules(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "job_rules_test.mufinder", "Jobs")
        job = service.add_job(
            doc,
            label="Demo",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_geom_opt",
        )

        assert doc.jobs[job.id] is job
        assert job.status == JobStatus.DEFINED

        service.submit_job(job)
        assert job_status_word(job) == "submitting"
        assert job.submitted_at is not None

        service.mark_job_active(job, JobActivity.QUEUED, remote_job_id="123")
        assert job_status_word(job) == "queued"
        service.mark_job_active(job, JobActivity.RUNNING)
        assert job.started_at is not None
        service.mark_job_active(job, JobActivity.RETRIEVING)
        assert job_status_word(job) == "retrieving"
        service.complete_job(job)

        assert job.status == JobStatus.COMPLETED
        assert job.remote_job_id == "123"
        assert job.completed_at is not None
        assert job.error_message is None

        with pytest.raises(ValueError):
            service.mark_job_active(job, JobActivity.RUNNING)

    def test_mark_job_queued_without_a_remote_id_keeps_it_unset(self, tmp_path: Path) -> None:
        service, doc, _host = _document_with_host(tmp_path)
        job = service.add_job(
            doc, label="Q", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
        )

        service.submit_job(job)
        service.mark_job_active(job, JobActivity.QUEUED)

        assert job_status_word(job) == "queued"
        assert job.remote_job_id is None

    def test_fail_job_records_the_error_and_cancel_job_the_completion_time(
        self, tmp_path: Path
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)
        failed = service.add_job(
            doc, label="F", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
        )
        cancelled = service.add_job(
            doc, label="C", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
        )

        service.submit_job(failed)
        service.mark_job_active(failed, JobActivity.RUNNING)
        service.end_job(failed, EndReason.UNKNOWN, "boom")
        service.end_job(cancelled, EndReason.CANCELLED)

        assert job_status_word(failed) == "failed"
        assert failed.error_message == "boom"
        assert job_status_word(cancelled) == "cancelled"
        assert cancelled.completed_at is not None

    def test_reset_failed_job_sets_defined_state(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "job_reset_test.mufinder", "JobReset")
        job = service.add_job(
            doc,
            label="ResetMe",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )

        service.submit_job(job)
        job.remote_directory = "/remote/work/ResetMe"
        job.num_processes = 8
        service.mark_job_active(job, JobActivity.RUNNING)
        service.end_job(job, EndReason.UNKNOWN, "failure")

        assert job_status_word(job) == "failed"
        assert job.error_message == "failure"

        service.reset_failed_job(job)

        assert job.status == JobStatus.DEFINED
        assert job.error_message is None
        assert job.submitted_at is None
        assert job.started_at is None
        assert job.completed_at is None
        assert job.remote_directory is None
        assert job.num_processes is None

    def test_reset_failed_job_allows_cancelled_jobs(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "job_reset_cancelled_test.mufinder", "JobResetCancelled"
        )
        job = service.add_job(
            doc,
            label="ResetCancelled",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )

        service.submit_job(job)
        job.num_processes = 4
        service.end_job(job, EndReason.CANCELLED)

        assert job_status_word(job) == "cancelled"

        service.reset_failed_job(job)

        assert job.status == JobStatus.DEFINED
        assert job.error_message is None
        assert job.submitted_at is None
        assert job.started_at is None
        assert job.completed_at is None
        assert job.num_processes is None

    def test_stop_job_sets_stopped_state(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "job_stop_test.mufinder", "JobStop")
        job = service.add_job(
            doc,
            label="StopMe",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )

        service.submit_job(job)
        service.mark_job_active(job, JobActivity.RUNNING)
        service.end_job(job, EndReason.WALLTIME, "walltime reached")

        assert job_status_word(job) == "stopped"
        assert job.error_message == "walltime reached"
        assert job.completed_at is not None

    def test_reset_failed_job_allows_stopped_jobs(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "job_reset_stopped_test.mufinder", "JobResetStopped"
        )
        job = service.add_job(
            doc,
            label="ResetStopped",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )

        service.submit_job(job)
        job.num_processes = 16
        service.mark_job_active(job, JobActivity.RUNNING)
        service.end_job(job, EndReason.WALLTIME, "timeout")

        service.reset_failed_job(job)

        assert job.status == JobStatus.DEFINED
        assert job.error_message is None
        assert job.submitted_at is None
        assert job.started_at is None
        assert job.completed_at is None
        assert job.num_processes is None

    def test_record_job_submission_appends_one_provenance_milestone(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "job_submission_log.mufinder", "JobSubmissionLog")
        job = service.add_job(
            doc,
            label="Conv300",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )

        service.submit_job(job)
        job.remote_job_id = "12345"
        job.remote_directory = "/remote/work/Conv300"
        job.num_processes = 16
        service.record_job_submission(doc, jobs=[job], execution_target="local")

        assert doc.provenance[-1].action == "submit_jobs"
        assert doc.provenance[-1].parameters["job_labels"] == ["Conv300"]
        assert doc.provenance[-1].parameters["execution_target"] == "local"
        assert doc.provenance[-1].parameters["jobs"] == [
            {
                "job_id": str(job.id),
                "label": "Conv300",
                "calc_type": "castep_convergence_cutoff",
                "status": "submitting",
                "execution_target": "local",
                "remote_job_id": "12345",
                "remote_directory": "/remote/work/Conv300",
                "num_processes": 16,
                "submitted_at": job.submitted_at.isoformat() if job.submitted_at else None,
            }
        ]

    def test_a_neb_job_and_its_configuration_name_the_path_as_energy_barriers_shows_it(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, source, output_root = seed_energy_barriers_document(service, tmp_path)
        hop = energy_barrier_hop_names(document)[source["key"]]
        configured = service.register_nudged_elastic_band_definition(
            document,
            input_structure_ids=[document.project.host_structure_id],
            input_site_ids=[],
            parameters={"method": "NEB", "sources": [source]},
            output_directory=output_root,
        )
        job = service.add_job(
            document,
            label="barrier_siteA_to_siteB_path1_neb",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        )
        configured.parameters["job_ids_by_label"] = {source["key"]: str(job.id)}
        service.submit_job(job)

        service.record_job_submission(document, jobs=[job], execution_target="local")

        configure, submission = document.provenance[-2:]
        assert hop == "siteA → siteB"
        assert configure.parameters["shown_source_names"] == {source["key"]: hop}
        assert submission.parameters["jobs"][0]["row_label"] == hop
        configured_card, launched_card = [
            entry for day in build_journal("Hop", document.provenance).days for entry in day.entries
        ]
        assert configured_card.detail_lines == (f"1 source: {hop}",)
        assert launched_card.title == "NEB calculation launched"
        assert [row.label for row in launched_card.job_rows] == [hop]

        # A legacy LST/QST search of the same path keeps its own label.
        legacy = service.add_job(
            document,
            label="legacy_search",
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type="castep_transition_state_search",
        )
        older = CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type="castep_transition_state_search_set",
            parameters={"job_ids_by_label": {source["key"]: str(legacy.id)}},
        )
        document.calculations[older.id] = older
        service.record_job_terminal_event(document, action="job_cancelled", job=legacy)
        assert "row_label" not in document.provenance[-1].parameters

        # The entries keep the names they were written with, through a rename and a reload.
        for site in document.sites.values():
            site.label = f"renamed {site.label}"
        service.save_project(document)
        reopened = service.load_project(document.project_root)
        cards = [
            entry for day in build_journal("Hop", reopened.provenance).days for entry in day.entries
        ]
        assert cards[0].detail_lines == (f"1 source: {hop}",)
        assert [row.label for row in cards[1].job_rows] == [hop]

    def test_record_job_submission_includes_a_job_already_running(self, tmp_path: Path) -> None:
        # A job can start before its batch is recorded; the Journal folds its outcome
        # into the batch only if the submission lists it.
        service = ProjectService()
        doc = service.create_project(tmp_path / "job_running_log.mufinder", "JobRunningLog")
        queued, running, failed = (
            service.add_job(
                doc,
                label=label,
                workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
                calc_type="castep_convergence_cutoff",
            )
            for label in ("Queued", "Running", "Failed")
        )
        for job in (queued, running, failed):
            service.submit_job(job)
        running.status = JobStatus.ACTIVE
        running.activity = JobActivity.RUNNING
        failed.status = JobStatus.ENDED
        failed.end_reason = EndReason.UNKNOWN

        service.record_job_submission(doc, jobs=[queued, running, failed], execution_target="local")

        assert doc.provenance[-1].parameters["job_labels"] == ["Queued", "Running"]

    @pytest.mark.parametrize("submitted", [False, True])
    def test_hyperfine_job_details_keep_shielding_information(
        self, tmp_path: Path, submitted: bool
    ) -> None:
        from mufinder.services.journal import build_journal, entry_details

        service = ProjectService()
        doc = service.create_project(tmp_path / "metal.mufinder", "Metal")
        job = service.add_job(
            doc,
            label="Fe",
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type="castep_hyperfine",
        )
        if submitted:
            service.submit_job(job)
            service.record_job_submission(doc, jobs=[job], execution_target="local")
        result = Result(
            result_type=job.calc_type, data={"warnings": [SHIELDING_WARNING, "WARNING: other"]}
        )
        service.record_job_terminal_event(doc, action="job_completed", job=job, result=result)
        assert doc.provenance[-1].parameters["warnings_count"] == 1
        service.save_project(doc)
        loaded = service.load_project(doc.project_root)
        entries = [
            entry for day in build_journal("Metal", loaded.provenance).days for entry in day.entries
        ]
        (entry,) = [item for item in entries if item.job_rows or item.linked_job_id == job.id]
        assert any(SHIELDING_WARNING in line for line in entry_details(entry).lines)
        assert bool(entry.job_rows) == submitted

    def test_record_job_terminal_events_and_reset_append_provenance(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "job_terminal_log.mufinder", "JobTerminalLog")
        job = service.add_job(
            doc,
            label="Relax1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        result = Result(
            result_type=job.calc_type,
            data={"total_energy": -500.0, "max_force": 0.03, "warnings": [SHIELDING_WARNING]},
            derived_structure_ids=[uuid4()],
        )

        service.record_job_terminal_event(doc, action="job_completed", job=job, result=result)
        service.record_job_terminal_event(
            doc, action="job_failed", job=job, error_message="Submission failed"
        )
        service.record_job_reset(doc, job=job, cleaned_output_directory=True)

        completed, failed, reset = doc.provenance[-3:]
        assert [record.action for record in (completed, failed, reset)] == [
            "job_completed",
            "job_failed",
            "job_reset",
        ]
        assert completed.parameters["result_total_energy"] == -500.0
        assert completed.parameters["result_max_force"] == 0.03
        assert completed.parameters["warnings_count"] == 1
        assert completed.parameters["derived_structure_count"] == 1
        assert {job.id, result.id, *result.derived_structure_ids} <= set(
            completed.output_entity_ids
        )
        assert failed.parameters["error_message"] == "Submission failed"
        assert "failed" in failed.description.lower()
        assert reset.parameters["cleaned_output_directory"] is True
        assert reset.job_id == job.id

    def test_job_records_carry_the_charge_state_and_row_label_of_a_muon_relaxation(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        positive, muonium = (
            service.add_job(
                doc,
                label=f"{prefix}_site_1",
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=f"castep_{prefix}_relaxation",
            )
            for prefix in ("positivemuon", "muonium")
        )
        _bind_jobs(
            doc,
            WorkflowStage.MUON_RELAXATION,
            {"positivemuon:Site 1": positive, "muonium:Site 1": muonium},
        )
        for job in (positive, muonium):
            service.submit_job(job)

        service.record_job_submission(doc, jobs=[muonium], execution_target="local")
        submitted = doc.provenance[-1].parameters
        service.record_job_submission(doc, jobs=[positive, muonium], execution_target="local")
        mixed = doc.provenance[-1].parameters
        service.record_job_terminal_event(doc, action="job_completed", job=muonium)
        completed = doc.provenance[-1].parameters
        service.record_job_dismissed(doc, job=positive)
        dismissed = doc.provenance[-1].parameters

        assert submitted["charge_state"] == "muonium"
        assert submitted["jobs"][0]["charge_state"] == "muonium"
        assert submitted["jobs"][0]["row_label"] == "Site 1"
        assert "charge_state" not in mixed
        assert [job["charge_state"] for job in mixed["jobs"]] == ["positive_muon", "muonium"]
        assert completed["charge_state"] == "muonium"
        assert completed["row_label"] == "Site 1"
        assert dismissed["charge_state"] == "positive_muon"

    def test_a_configure_record_keeps_the_configuration_a_later_edit_changes(
        self, tmp_path: Path
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        definition = service.register_muon_relaxation_definition(
            doc,
            host_structure_id=host.id,
            parameters={"rows": [{"label": "Site 1", "charge_state": "muonium"}]},
            output_directory=doc.project_root / "files" / "muon_relaxation",
        )

        definition.parameters["configuration"]["rows"].append({"label": "Site 2"})

        record = doc.provenance[-1]
        assert record.action == "configure_muon_relaxation"
        assert record.parameters["configuration"]["rows"] == [
            {"label": "Site 1", "charge_state": "muonium"}
        ]

    def test_job_records_name_the_row_of_other_workflows_and_leave_out_a_charge_state(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        relax = service.add_job(
            doc,
            label="pristine_relax_relax_1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        site = MuonSite(label="Attached-F Site 1")
        doc.sites[site.id] = site
        phonon = service.add_job(
            doc,
            label="quantum_phonon_Attached-F_Site_1",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon",
        )
        unbound = service.add_job(
            doc,
            label="cutoff_300",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        _bind_jobs(doc, WorkflowStage.PRISTINE_RELAXATION, {"relax_1": relax})
        quantum = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon_set",
            # Bound only through the phonon mapping, as a loaded definition can be.
            parameters={"phonon_job_ids_by_label": {f"{site.id}:muonium": str(phonon.id)}},
        )
        doc.calculations[quantum.id] = quantum

        for job in (relax, phonon, unbound):
            service.record_job_terminal_event(doc, action="job_completed", job=job)
        relax_record, phonon_record, unbound_record = (
            record.parameters for record in doc.provenance[-3:]
        )

        assert relax_record["row_label"] == "relax_1"
        # A site that is not an eligible relaxed site keeps the label its row was bound by.
        assert phonon_record["row_label"] == "Attached-F Site 1_muonium"
        assert "row_label" not in unbound_record
        assert not {"charge_state"} & {*relax_record, *phonon_record, *unbound_record}

    def test_a_phonon_job_record_names_its_site_as_quantum_corrections_shows_it(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        pinned = add_relaxed_muon_site(doc, label="Manual Site 1")
        never_grouped = add_relaxed_muon_site(doc, label="Manual Site 2", total_energy=-99.0)
        scratch = add_relaxed_muon_site(
            doc, label="Manual Site 1", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE
        )
        muonium_relaxation = doc.jobs[relaxation_job_id(doc, scratch)]
        del doc.sites[scratch.id]
        bind_muon_relaxation_row(doc, pinned, muonium_relaxation, "muonium")
        pin_workspace(
            doc,
            clustered_workspace(
                host, [ClusterSpec(1, relaxation_job_id(doc, pinned), wyckoff_label="24d")]
            ),
        )
        keys = [str(pinned.id), str(never_grouped.id), f"{pinned.id}:muonium"]
        phonons = [
            service.add_job(
                doc,
                label=f"quantum_phonon_{index}",
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                calc_type="castep_quantum_phonon",
            )
            for index, _key in enumerate(keys)
        ]
        quantum = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type="castep_quantum_phonon_set",
            parameters={
                "phonon_job_ids_by_label": {
                    key: str(job.id) for key, job in zip(keys, phonons, strict=True)
                }
            },
        )
        doc.calculations[quantum.id] = quantum
        for job in phonons:
            service.submit_job(job)

        service.record_job_submission(doc, jobs=phonons, execution_target="local")
        submitted = doc.provenance[-1].parameters
        service.record_job_terminal_event(doc, action="job_failed", job=phonons[0])
        failed = doc.provenance[-1]

        names = ["24d · site 1", "Manual Site 2", "Manual Site 1 (muonium)"]
        # The Site catalogue's record name; otherwise the site's own label, and a source
        # relaxed in the site's second charge state says which.
        assert [job["row_label"] for job in submitted["jobs"]] == names
        assert failed.parameters["row_label"] == "24d · site 1"
        assert (
            build_journal("Names", [failed])
            .days[0]
            .entries[0]
            .body.startswith("Phonon calculation for 24d · site 1 failed on this computer.")
        )

        # The configuration names its sources the same way, and its card shows those names.
        configured = service.register_quantum_phonon_definition(
            doc,
            input_structure_ids=[host.id],
            input_site_ids=[pinned.id, never_grouped.id],
            parameters={
                "sources": [
                    {"key": key, "label": f"label {index}"} for index, key in enumerate(keys)
                ]
            },
            output_directory=doc.project_root / "files" / "quantum",
        )
        record = doc.provenance[-1]
        assert record.parameters["calculation_definition_id"] == str(configured.id)
        assert record.parameters["shown_source_names"] == dict(zip(keys, names, strict=True))
        # The bulk lookup names each row as the one-row lookup does.
        from mufinder.services.muon_sites_summary import (
            relaxed_site_row_name,
            relaxed_site_row_names,
        )

        assert relaxed_site_row_names(doc, [*keys, "gone"]) == {
            key: relaxed_site_row_name(doc, key) for key in keys
        }
        (entry,) = build_journal("Configured", [record]).days[0].entries
        assert entry.detail_lines == (f"3 sources: {', '.join(names)}",)

    def test_a_hyperfine_job_record_names_its_site_as_hyperfine_coupling_shows_it(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        pinned = add_relaxed_muon_site(doc, label="Manual Site 1")
        never_grouped = add_relaxed_muon_site(doc, label="Manual Site 2", total_energy=-99.0)
        scratch = add_relaxed_muon_site(
            doc, label="Manual Site 1", charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE
        )
        muonium_relaxation = doc.jobs[relaxation_job_id(doc, scratch)]
        del doc.sites[scratch.id]
        bind_muon_relaxation_row(doc, pinned, muonium_relaxation, "muonium")
        pin_workspace(
            doc,
            clustered_workspace(
                host, [ClusterSpec(1, relaxation_job_id(doc, pinned), wyckoff_label="24d")]
            ),
        )
        ineligible = MuonSite(label="Attached-F Site 1")
        doc.sites[ineligible.id] = ineligible

        keys = [
            str(pinned.id),
            str(never_grouped.id),
            f"{pinned.id}:muonium",
            f"{ineligible.id}:muonium",
        ]
        hyperfine_jobs = [
            service.add_job(
                doc,
                label=f"hyperfine_{index}",
                workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
                calc_type="castep_hyperfine",
            )
            for index, _key in enumerate(keys)
        ]
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type="castep_hyperfine_set",
            parameters={
                "job_ids_by_label": {
                    key: str(job.id) for key, job in zip(keys, hyperfine_jobs, strict=True)
                }
            },
        )
        doc.calculations[definition.id] = definition
        for job in hyperfine_jobs:
            service.submit_job(job)

        service.record_job_submission(doc, jobs=hyperfine_jobs, execution_target="local")
        submitted = doc.provenance[-1].parameters
        service.record_job_terminal_event(doc, action="job_failed", job=hyperfine_jobs[0])
        failed = doc.provenance[-1]
        service.record_job_reset(doc, job=hyperfine_jobs[2], cleaned_output_directory=False)
        reset = doc.provenance[-1]
        service.record_job_dismissed(doc, job=hyperfine_jobs[1])
        dismissed = doc.provenance[-1]

        names = [
            "24d · site 1",
            "Manual Site 2",
            "Manual Site 1 (muonium)",
            "Attached-F Site 1_muonium",
        ]
        assert [job["row_label"] for job in submitted["jobs"]] == names
        assert failed.parameters["row_label"] == "24d · site 1"
        assert reset.parameters["row_label"] == "Manual Site 1 (muonium)"
        assert dismissed.parameters["row_label"] == "Manual Site 2"
        assert [
            entry.body
            for day in build_journal("Names", [failed, reset, dismissed]).days
            for entry in day.entries
        ] == [
            "Hyperfine calculation for 24d · site 1 failed on this computer.",
            "Reset hyperfine calculation for Manual Site 1 (muonium) back to the ready-to-submit state.",
            "Dismissed hyperfine calculation for Manual Site 2 from the Job Dashboard.",
        ]

    def test_entries_saved_before_sites_were_named_as_their_pages_show_keep_their_text(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        site = add_relaxed_muon_site(doc, label="Manual Site 1")
        pin_workspace(
            doc,
            clustered_workspace(
                host, [ClusterSpec(1, relaxation_job_id(doc, site), wyckoff_label="24d")]
            ),
        )
        old_records = [
            ProvenanceRecord(
                action="job_completed",
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                parameters={
                    "job_label": "quantum_phonon_Manual_Site_1",
                    "row_label": "Manual Site 1",
                },
                job_id=uuid4(),
            ),
            ProvenanceRecord(
                action="quantum_corrected",
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                parameters={"site_label": "Manual Site 1", "muon_zpe_total_eV": 0.558},
            ),
            ProvenanceRecord(
                action="barrier_calculated",
                workflow_stage=WorkflowStage.ENERGY_BARRIERS,
                parameters={
                    "start_label": "24d · cluster 1",
                    "end_label": "Manual Site 2",
                    "forward_barrier_eV": 0.495,
                },
            ),
            ProvenanceRecord(
                action="field_calculated",
                workflow_stage=WorkflowStage.MAGNETIC_FIELD,
                parameters={"site_label": "Analysis cluster 1", "kind": "commensurate"},
            ),
        ]
        for record in old_records:
            service.append_provenance(doc, record)
        before = render_journal_text(build_journal("Old", doc.provenance))
        service.save_project(doc)

        reopened = service.load_project(doc.project_root)
        after = render_journal_text(build_journal("Old", reopened.provenance))

        assert after == before
        for text in (
            "Phonon calculation for Manual Site 1 finished",
            "ZPE at Manual Site 1: 0.558 eV",
            "Barrier 24d · cluster 1 → Manual Site 2: 495 meV",
            "Field at Analysis cluster 1",
        ):
            assert text in after

    def test_lifecycle_transitions_do_not_append_intermediate_provenance(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "job_transition_no_log.mufinder", "JobTransitionNoLog"
        )
        job = service.add_job(
            doc,
            label="NoJournalNoise",
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source",
        )

        service.submit_job(job)
        service.mark_job_active(job, JobActivity.QUEUED, remote_job_id="123")
        service.mark_job_active(job, JobActivity.RUNNING)
        service.mark_job_active(job, JobActivity.RETRIEVING)

        assert doc.provenance == []

    def test_job_num_processes_roundtrip(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "job_processes_roundtrip.mufinder"
        doc = service.create_project(root, "JobProcessesRoundtrip")
        job = service.add_job(
            doc,
            label="ProcJob",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        job.num_processes = 32
        job.remote_directory = "/remote/work/ProcJob"

        service.save_project(doc)
        loaded = service.load_project(root)

        loaded_job = loaded.jobs[job.id]
        assert loaded_job.num_processes == 32
        assert loaded_job.remote_directory == "/remote/work/ProcJob"

    def test_job_monitor_metadata_and_dismissal_roundtrip(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "job_monitor_roundtrip.mufinder"
        doc = service.create_project(root, "JobMonitorRoundtrip")
        job = service.add_job(
            doc,
            label="MonitorJob",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        checked_at = datetime(2026, 7, 4, 12, 30, tzinfo=UTC)
        dismissed_at = datetime(2026, 7, 4, 13, 0, tzinfo=UTC)
        job.last_checked_at = checked_at
        job.last_status_source = "scheduler_poll"
        job.last_status_message = "scheduler reports RUNNING"
        job.dismissed_at = dismissed_at

        service.save_project(doc)
        loaded = service.load_project(root)

        loaded_job = loaded.jobs[job.id]
        assert loaded_job.last_checked_at == checked_at
        assert loaded_job.last_status_source == "scheduler_poll"
        assert loaded_job.last_status_message == "scheduler reports RUNNING"
        assert loaded_job.dismissed_at == dismissed_at

    def test_reset_failed_job_clears_monitor_metadata_and_dismissal(self) -> None:
        service = ProjectService()
        job = Job(
            label="ResetMonitor",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            status=JobStatus.ENDED,
            end_reason=EndReason.UNKNOWN,
        )
        job.last_checked_at = utc_now()
        job.last_status_source = "watchdog"
        job.last_status_message = "stopped by the job watchdog"
        job.dismissed_at = utc_now()

        service.reset_failed_job(job)

        assert job.last_checked_at is None
        assert job.last_status_source is None
        assert job.last_status_message is None
        assert job.dismissed_at is None

    def test_import_structure_file_sets_active_host_and_copies_source(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "import_test.mufinder", "Import")

        source = tmp_path / "input.cif"
        atoms = Atoms(
            "SiO",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
            pbc=True,
        )
        ase_write(source, atoms)

        structure = service.import_structure_file(doc, source, make_active=True)

        assert doc.project.host_structure_id == structure.id
        assert structure.source_file is not None
        copied = doc.project_root / structure.source_file
        assert copied.exists()
        assert len(doc.provenance) == 1

    def test_import_structure_file_deduplicates_copy_name(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "import_dup.mufinder", "ImportDup")

        source = tmp_path / "same_name.cif"
        atoms = Atoms(
            "Si",
            scaled_positions=[[0.0, 0.0, 0.0]],
            cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            pbc=True,
        )
        ase_write(source, atoms)

        first = service.import_structure_file(doc, source)
        second = service.import_structure_file(doc, source)

        assert first.source_file != second.source_file
        assert (doc.project_root / first.source_file).exists()
        assert (doc.project_root / second.source_file).exists()

    def test_workflow_supercell_asset_roundtrip_and_selection_state(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "workflow_supercell_roundtrip.mufinder"
        doc = service.create_project(root, "WorkflowSupercell")
        host = silicon_oxide_host()
        host.properties["atomic_spins"] = [1.0, 0.0, -1.0]
        host.properties["propagation_vector"] = [0.0, 0.0, 0.5]
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            reuse_existing=False,
        )
        service.use_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            asset_structure_id=asset.id,
        )
        service.save_project(doc)

        loaded = service.load_project(root)
        resolution = service.resolve_workflow_structure(
            loaded,
            WorkflowStage.CONVERGENCE_CUTOFF,
            normalize_state=True,
        )

        assert (
            loaded.ui_state["workflow_supercells"]["convergence_cutoff"]["mode"]
            == "saved_supercell"
        )
        assert loaded.ui_state["workflow_supercells"]["convergence_cutoff"]["structure_id"] == str(
            asset.id
        )
        assert resolution.structure is not None
        assert resolution.structure.id == asset.id
        assert resolution.selected_asset is not None
        assert resolution.selected_asset.matrix == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert resolution.source_workflow_stage == WorkflowStage.CONVERGENCE_CUTOFF
        assert (
            loaded.structures[asset.id].properties["supercell_asset"]["owner_workflow_stage"]
            == "convergence_cutoff"
        )

    def test_use_workflow_supercell_asset_shares_the_cell_with_other_workflows(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "workflow_supercell_share.mufinder", "WorkflowShare"
        )
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        source_asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            reuse_existing=False,
        )

        selected = service.use_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            asset_structure_id=source_asset.id,
        )

        assert selected.id == source_asset.id
        assert selected.properties["supercell_asset"]["owner_workflow_stage"] == "muon_relaxation"
        assert [
            asset.structure_id
            for asset in service.list_workflow_supercell_assets(doc, host_structure_id=host.id)
        ] == [source_asset.id]

    def test_supercell_asset_without_an_owner_and_seed_round_trip_through_save(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        now = utc_now()
        monkeypatch.setattr("mufinder.domain.models.utc_now", lambda: now)
        service = ProjectService()
        doc = service.create_project(tmp_path / "neutral_supercell.mufinder", "NeutralSupercell")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        # A project saved before the field stopped being written still holds its value.
        doc.project.supercell_matrix = [[3, 0, 0], [0, 3, 0], [0, 0, 1]]
        older = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=None,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            label="Alpha",
        )
        newer = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=None,
            host_structure_id=host.id,
            matrix=[[1, 0, 0], [0, 2, 0], [0, 0, 1]],
            label="Beta",
        )

        service.save_project(doc)
        loaded = service.load_project(doc.project_root)

        assert loaded.project.supercell_matrix == [[3, 0, 0], [0, 3, 0], [0, 0, 1]]
        assert (
            loaded.structures[older.id].properties["supercell_asset"]["owner_workflow_stage"]
            is None
        )
        assert {
            asset.structure_id
            for asset in service.list_workflow_supercell_assets(loaded, host_structure_id=host.id)
        } == {older.id, newer.id}
        assert service.supercell_editor_seed_matrix(loaded) == [[1, 0, 0], [0, 2, 0], [0, 0, 1]]

    def test_workflow_supercell_asset_rename_update_and_delete(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "workflow_supercell_edit.mufinder", "WorkflowEdit")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            label="Initial cell",
            reuse_existing=False,
        )

        renamed = service.rename_workflow_supercell_asset(
            doc,
            asset_structure_id=asset.id,
            label="Production 2x1x1",
        )
        assert renamed.label == "Production 2x1x1"

        updated = service.update_workflow_supercell_asset_matrix(
            doc,
            asset_structure_id=asset.id,
            matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            label="Production 2x2x1",
        )
        assert updated.id == asset.id
        assert updated.label == "Production 2x2x1"
        assert len(updated.species) == len(host.species) * 4
        assert updated.properties["supercell_asset"]["matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 1]]

        service.use_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            asset_structure_id=asset.id,
        )
        removed = service.delete_workflow_supercell_asset(doc, asset_structure_id=asset.id)

        assert removed.id == asset.id
        assert asset.id not in doc.structures
        assert doc.ui_state["workflow_supercells"]["pristine_relaxation"]["mode"] == "unit_cell"

    def test_workflow_supercell_asset_delete_and_matrix_update_block_frozen_definitions(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "workflow_supercell_frozen.mufinder", "WorkflowFrozen"
        )
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            reuse_existing=False,
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            input_structure_ids=[asset.id],
        )
        doc.calculations[definition.id] = definition

        assert service.supercell_asset_is_frozen(doc, asset_structure_id=asset.id)
        assert service.supercell_asset_references(doc, asset_structure_id=asset.id) == [
            "convergence_cutoff calculation 'castep_convergence_cutoff'"
        ]
        with pytest.raises(ValueError, match="configured calculations"):
            service.update_workflow_supercell_asset_matrix(
                doc,
                asset_structure_id=asset.id,
                matrix=[[3, 0, 0], [0, 1, 0], [0, 0, 1]],
            )
        with pytest.raises(ValueError, match="configured calculations"):
            service.delete_workflow_supercell_asset(doc, asset_structure_id=asset.id)

    def test_clear_workflow_supercell_selection_restores_the_unit_cell(
        self, tmp_path: Path
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)
        service.set_workflow_supercell_selection(
            doc,
            WorkflowStage.CONVERGENCE_CUTOFF,
            WorkflowSupercellSelection(mode="saved_supercell", structure_id=uuid4()),
        )

        service.clear_workflow_supercell_selection(doc, WorkflowStage.CONVERGENCE_CUTOFF)

        assert (
            service.get_workflow_supercell_selection(doc, WorkflowStage.CONVERGENCE_CUTOFF).mode
            == "unit_cell"
        )

    def test_workflow_supercell_asset_operations_reject_invalid_targets(
        self, tmp_path: Path
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        matrix = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]

        with pytest.raises(ValueError, match="must reference a known structure"):
            service.create_workflow_supercell_asset(
                doc,
                workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
                host_structure_id=uuid4(),
                matrix=matrix,
            )
        with pytest.raises(ValueError, match="3x3 integer matrix"):
            service.create_workflow_supercell_asset(
                doc,
                workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
                host_structure_id=host.id,
                matrix=matrix[:2],
            )
        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            host_structure_id=host.id,
            matrix=matrix,
            reuse_existing=False,
        )

        with pytest.raises(ValueError, match="not a saved supercell asset"):
            service.rename_workflow_supercell_asset(doc, asset_structure_id=host.id, label="x")
        with pytest.raises(ValueError, match="must not be empty"):
            service.rename_workflow_supercell_asset(doc, asset_structure_id=asset.id, label="  ")
        with pytest.raises(ValueError, match="does not exist"):
            service.update_workflow_supercell_asset_matrix(
                doc, asset_structure_id=uuid4(), matrix=matrix
            )
        with pytest.raises(ValueError, match="not a saved supercell asset"):
            service.update_workflow_supercell_asset_matrix(
                doc, asset_structure_id=host.id, matrix=matrix
            )
        with pytest.raises(ValueError, match="3x3 integer matrix"):
            service.update_workflow_supercell_asset_matrix(
                doc, asset_structure_id=asset.id, matrix=[[2, 0, 0]]
            )
        with pytest.raises(ValueError, match="not a saved supercell asset"):
            service.delete_workflow_supercell_asset(doc, asset_structure_id=host.id)
        with pytest.raises(ValueError, match="does not exist"):
            service.use_workflow_supercell_asset(
                doc, workflow_stage=WorkflowStage.UEP, asset_structure_id=uuid4()
            )
        with pytest.raises(ValueError, match="not a saved supercell asset"):
            service.use_workflow_supercell_asset(
                doc, workflow_stage=WorkflowStage.UEP, asset_structure_id=host.id
            )
        # Only known saved assets are ever repaired.
        assert service.repair_supercell_asset_if_needed(doc, structure_id=uuid4()) is False
        assert service.repair_supercell_asset_if_needed(doc, structure_id=host.id) is False

    def test_use_workflow_supercell_asset_requires_a_host(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "no_host.mufinder", "NoHost")

        with pytest.raises(ValueError, match="Load a host structure"):
            service.use_workflow_supercell_asset(
                doc, workflow_stage=WorkflowStage.UEP, asset_structure_id=uuid4()
            )

    def test_supercell_asset_references_include_an_active_selection_without_freezing_it(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            reuse_existing=False,
        )
        service.use_workflow_supercell_asset(
            doc, workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF, asset_structure_id=asset.id
        )

        references = service.supercell_asset_references(doc, asset_structure_id=asset.id)

        assert any("active selection" in reference for reference in references)
        assert service.supercell_asset_is_frozen(doc, asset_structure_id=asset.id) is False

    def test_resolve_workflow_structure_falls_back_to_unit_cell_for_mismatched_host(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "workflow_supercell_host_change.mufinder", "WorkflowHostChange"
        )
        first_host = silicon_oxide_host()
        second_host = Structure(
            label="OtherHost",
            origin="imported",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(doc, first_host)
        service.add_structure(doc, second_host)
        doc.project.host_structure_id = first_host.id

        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            host_structure_id=first_host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            reuse_existing=False,
        )
        service.use_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            asset_structure_id=asset.id,
        )

        doc.project.host_structure_id = second_host.id
        resolution = service.resolve_workflow_structure(
            doc,
            WorkflowStage.CONVERGENCE_CUTOFF,
            normalize_state=True,
        )

        assert resolution.structure is not None
        assert resolution.structure.id == second_host.id
        assert resolution.selected_asset is None
        assert resolution.normalized_selection.mode == "unit_cell"
        assert resolution.fell_back_to_unit_cell is True
        assert doc.ui_state["workflow_supercells"]["convergence_cutoff"]["mode"] == "unit_cell"
        assert resolution.available_assets == []

        # The selection was rewritten, so the next resolution sees a plain unit cell.
        assert (
            service.resolve_workflow_structure(
                doc, WorkflowStage.CONVERGENCE_CUTOFF
            ).fell_back_to_unit_cell
            is False
        )

    def test_workflow_supercell_helpers_handle_invalid_metadata_and_defaults(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        doc = service.create_project(
            tmp_path / "workflow_supercell_helpers.mufinder", "WorkflowHelpers"
        )
        doc.ui_state["workflow_supercells"] = "bad-state"

        selection = service.get_workflow_supercell_selection(doc, WorkflowStage.CONVERGENCE_CUTOFF)
        assert selection.mode == "unit_cell"
        assert isinstance(doc.ui_state["workflow_supercells"], dict)
        assert service.list_workflow_supercell_assets(doc, host_structure_id=None) == []

        magnetic = Structure(
            label="Magnetic",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Fe"],
            fractional_positions=[[0.0, 0.0, 0.0]],
            properties={
                "atomic_spins": ["bad"],
                "magnetic_structure": {
                    "propagation_vector": ["bad", 0.25, 0.5],
                    "moments": [{"vector": [0.0, 0.0, 1.25]}],
                },
            },
        )
        assert service.structure_atomic_spins(magnetic) == pytest.approx([1.25])
        assert service.structure_propagation_vector(magnetic) == pytest.approx([0.0, 0.25, 0.5])

        stale = Structure(
            label="StaleSpins",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Fe"],
            fractional_positions=[[0.0, 0.0, 0.0]],
            properties={
                "atomic_spins": [0.0],
                "magnetic_structure": {
                    "moments": [{"vector": [0.0, 0.0, 1.75]}],
                },
            },
        )
        assert service.structure_atomic_spins(stale) == pytest.approx([1.75])

    def test_resolve_workflow_structure_repairs_legacy_zero_spin_supercell_asset(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "legacy_spin_repair.mufinder", "LegacySpinRepair")
        host = silicon_oxide_host()
        host.properties["atomic_spins"] = [2.0, -2.0, 1.5]
        host.properties["magnetic_structure"] = {
            "moments": [
                {"label": "O1", "vector": [0.0, 0.0, 2.0], "coordinate_system": "cartesian"},
                {"label": "Si2", "vector": [0.0, 0.0, -2.0], "coordinate_system": "cartesian"},
                {"label": "O3", "vector": [0.0, 0.0, 1.5], "coordinate_system": "cartesian"},
            ],
            "propagation_vector": [0.0, 0.0, 0.0],
        }
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id

        asset = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            reuse_existing=False,
        )
        asset.properties["atomic_spins"] = [0.0] * len(asset.species)

        service.use_workflow_supercell_asset(
            doc,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            asset_structure_id=asset.id,
        )
        resolution = service.resolve_workflow_structure(
            doc,
            WorkflowStage.CONVERGENCE_CUTOFF,
            normalize_state=True,
        )

        assert resolution.structure is not None
        repaired_spins = resolution.structure.properties.get("atomic_spins")
        assert isinstance(repaired_spins, list)
        assert any(abs(float(value)) > 1e-9 for value in repaired_spins)

    def test_import_mcif_sets_project_magnetic_structure(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "import_mcif.mufinder"
        doc = service.create_project(root, "ImportMCIF")

        source = tmp_path / "magnetic.mcif"
        source.write_text(
            """
data_test
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 6
_cell_length_b 6
_cell_length_c 6
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_cell_wave_vector_x 0.0
_cell_wave_vector_y 0.0
_cell_wave_vector_z 0.25
loop_
    _atom_site_label
    _atom_site_type_symbol
    _atom_site_fract_x
    _atom_site_fract_y
    _atom_site_fract_z
    Fe1 Fe 0.0 0.0 0.0
loop_
    _atom_site_moment.label
    _atom_site_moment.crystalaxis_x
    _atom_site_moment.crystalaxis_y
    _atom_site_moment.crystalaxis_z
    Fe1 0.0 0.0 2.0
""".strip(),
            encoding="utf-8",
        )

        structure = service.import_structure_file(doc, source, make_active=True)
        assert structure.properties.get("magnetic_structure") is not None
        assert structure.properties.get("atomic_spins") == pytest.approx([2.0])
        assert structure.properties.get("propagation_vector") == pytest.approx([0.0, 0.0, 0.25])
        assert doc.project.magnetic_structure is not None
        assert doc.project.magnetic_structure["propagation_vector"] == pytest.approx(
            [0.0, 0.0, 0.25]
        )
        assert len(doc.project.magnetic_structure["propagation_vectors_rlu"]) == 1
        assert doc.project.magnetic_structure["propagation_vectors_rlu"][0] == pytest.approx(
            [0.0, 0.0, 0.25]
        )
        assert doc.project.magnetic_structure["moments"][0]["atom_index"] == 0

        service.save_project(doc)
        loaded = service.load_project(root)
        assert loaded.project.magnetic_structure is not None
        assert loaded.project.magnetic_structure["moments"][0]["vector"] == pytest.approx(
            [0.0, 0.0, 2.0]
        )

    def test_register_convergence_cutoff_definition_persists_snapshot(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "conv_snapshot.mufinder"
        doc = service.create_project(root, "ConvSnapshot")
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        definition = service.register_convergence_cutoff_definition(
            doc,
            host_structure_id=host.id,
            parameters={
                "name_prefix": "conv",
                "sweep_values": [300.0, 360.0],
                "shared_params": {"task": "SINGLEPOINT", "xc_functional": "PBE"},
                "overrides": [{"cutoffs": [360.0], "params": {"max_scf_cycles": 120}}],
            },
            output_directory=root / "files" / "convergence_cutoff",
        )

        assert definition.id in doc.calculations
        assert doc.calculations[definition.id].workflow_stage == WorkflowStage.CONVERGENCE_CUTOFF
        assert len(doc.provenance) >= 1
        assert doc.provenance[-1].action == "configure_convergence_cutoff"

        service.save_project(doc)
        loaded = service.load_project(root)
        loaded_definition = loaded.calculations[definition.id]
        assert loaded_definition.parameters["configuration"]["sweep_values"] == [300.0, 360.0]
        assert loaded_definition.parameters["job_ids_by_cutoff"] == {}

    def test_register_convergence_cutoff_definition_requires_a_known_structure(
        self, tmp_path: Path
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        with pytest.raises(ValueError, match="must reference a known structure"):
            service.register_convergence_cutoff_definition(
                doc,
                input_structure_id=uuid4(),
                parameters={"sweep_values": [400.0]},
                output_directory=tmp_path / "out",
            )


_SCHEMA_1_FIXTURE = Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v1_cutoff_sweep"


_SCHEMA_1_CUTOFF_ID = UUID("2a16e0b8-9427-4964-8009-503aa12bd7c1")


_SCHEMA_1_KPOINT_ID = UUID("382dc08c-6750-40f1-9967-8758b292d57e")


def _copy_schema_1_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "schema_v1.mufinder"
    shutil.copytree(_SCHEMA_1_FIXTURE, root)
    return root


_SCHEMA_2_FIXTURE = Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v2_relaxed_site"


_SCHEMA_2_RELAXED_SITE_ID = UUID("0d5c6e1a-8a3b-4f0e-9a7c-3c2b1d4e5f60")


_SCHEMA_2_STAGED_SITE_ID = UUID("7e2a9b4c-5d6f-4a1b-8c3d-9e0f1a2b3c4d")


def _copy_schema_2_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "schema_v2.mufinder"
    shutil.copytree(_SCHEMA_2_FIXTURE, root)
    return root


_SCHEMA_3_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v3_magnetic_results"
)


_SCHEMA_3_WORKSPACE_ID = "d3b07384-d9a0-4c9b-8f1e-2a3b4c5d6e7f"


def _copy_schema_3_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "schema_v3.mufinder"
    shutil.copytree(_SCHEMA_3_FIXTURE, root)
    return root


_SCHEMA_4_FIXTURE = Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v4_dipolar_tensor"


_SCHEMA_4_TENSOR_ID = "5b6c7d8e-9f0a-4b1c-8d2e-3f4a5b6c7d8e"


# The fixture stores muesr's raw face-centre tensor, in Å^-3, for a 3 Å simple cubic lattice.
_SCHEMA_4_TENSOR_T_PER_MUB = [[0.14885, 0.0, 0.0], [0.0, 0.14885, 0.0], [0.0, 0.0, -0.29770]]


def _schema_4_tensor(root_or_project) -> list[list[float]]:
    if isinstance(root_or_project, Path):
        record = json.loads(
            (root_or_project / "entities" / "results" / f"{_SCHEMA_4_TENSOR_ID}.json").read_text()
        )
        return record["data"]["results"][0]["dipolar_tensor_T_per_muB"]
    (record,) = magnetic_field_results(root_or_project, MAGNETIC_FIELD_PAGE_OWNER)
    assert record.result_type == MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE
    return record.data["results"][0]["dipolar_tensor_T_per_muB"]


_SCHEMA_5_FIXTURE = Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v5_relaxed_spins"


_SCHEMA_5_RELAXED_ID = UUID("c3d4e5f6-a7b8-4c9d-8e1f-2a3b4c5d6e7f")


_SCHEMA_6_JOB_STATES_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v6_job_states"
)


def _schema_6_job_payloads(root: Path) -> dict[str, dict[str, object]]:
    return {
        path.stem: json.loads(path.read_text())
        for path in (root / "entities" / "jobs").glob("*.json")
    }


_SCHEMA_7_UEP_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v7_uep_searches"
)


_UEP_JOBS = [f"6d0c4c1e-0000-4000-8000-00000000001{index}" for index in (1, 2, 3)]


_UEP_FIRST_RUN = UUID("6d0c4c1e-0000-4000-8000-000000000021")


_UEP_UNREAD_STATE = "6d0c4c1e-0000-4000-8000-000000000099"


_SCHEMA_8_ANALYSIS_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v8_analysis_workspaces"
)


_SCHEMA_8_FIRST_WS_ID = "8a1b2c3d-0000-4000-8000-000000000011"


_SCHEMA_9_SUMMARY_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v9_summary_pins"
)


_SCHEMA_10_MAGNETIC_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "projects" / "schema_v10_magnetic_fields"
)


class TestProjectServiceSchemaMigrations:
    def test_schema_1_project_loads_with_cutoff_energies_migrated_to_sweep_values(
        self,
        tmp_path: Path,
    ) -> None:
        root = _copy_schema_1_fixture(tmp_path)

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        cutoff = loaded.calculations[_SCHEMA_1_CUTOFF_ID].parameters["configuration"]
        assert cutoff["sweep_values"] == [300.0, 400.0, 500.0]
        assert "cutoff_energies" not in cutoff
        assert cutoff["overrides"] == [{"cutoffs": [500.0], "params": {"max_scf_cycles": 120}}]
        kpoint = loaded.calculations[_SCHEMA_1_KPOINT_ID].parameters["configuration"]
        assert kpoint["sweep_values"] == [[2, 2, 2], [4, 4, 4]]
        assert "cutoff_energies" not in kpoint
        # Provenance is history and the form state is not part of the migration.
        assert loaded.provenance[0].parameters["configuration"]["cutoff_energies"] == [
            300.0,
            400.0,
            500.0,
        ]
        assert loaded.ui_state["convergence_form"]["cutoff_energies"] == [300.0, 400.0, 500.0]
        assert "Prepared a cutoff convergence sweep with 3 cutoff values." in [
            entry.body
            for day in build_journal("Schema 1", loaded.provenance).days
            for entry in day.entries
        ]

    def test_schema_1_project_is_persisted_at_the_current_schema_by_the_next_save(
        self,
        tmp_path: Path,
    ) -> None:
        root = _copy_schema_1_fixture(tmp_path)
        service = ProjectService()

        service.save_project(service.load_project(root))

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        for definition_id in (_SCHEMA_1_CUTOFF_ID, _SCHEMA_1_KPOINT_ID):
            stored = json.loads(
                (root / "entities" / "calculations" / f"{definition_id}.json").read_text()
            )
            assert "cutoff_energies" not in stored["parameters"]["configuration"]
        assert (root / "provenance.jsonl").read_bytes() == (
            _SCHEMA_1_FIXTURE / "provenance.jsonl"
        ).read_bytes()

        reloaded = ProjectService().load_project(root)
        assert reloaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert reloaded.calculations[_SCHEMA_1_CUTOFF_ID].parameters["configuration"][
            "sweep_values"
        ] == [
            300.0,
            400.0,
            500.0,
        ]

    def test_schema_2_project_loads_with_initial_and_backfilled_relaxed_site_positions(
        self,
        tmp_path: Path,
    ) -> None:
        root = _copy_schema_2_fixture(tmp_path)

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        relaxed = loaded.sites[_SCHEMA_2_RELAXED_SITE_ID]
        assert relaxed.status == "relaxed"
        assert relaxed.initial_fractional_position == pytest.approx([0.1, 0.2, 0.3])
        assert relaxed.initial_cartesian_position == pytest.approx([0.4, 0.8, 1.2])
        # Backfilled from the linked run's result.
        assert relaxed.relaxed_fractional_position == pytest.approx([0.15, 0.25, 0.35])
        assert relaxed.current_fractional_position() == pytest.approx([0.15, 0.25, 0.35])
        staged = loaded.sites[_SCHEMA_2_STAGED_SITE_ID]
        assert staged.initial_fractional_position == pytest.approx([0.5, 0.5, 0.5])
        assert staged.relaxed_fractional_position is None
        assert staged.current_fractional_position() == pytest.approx([0.5, 0.5, 0.5])

    def test_schema_2_project_sites_are_rewritten_with_the_new_keys_by_the_next_save(
        self,
        tmp_path: Path,
    ) -> None:
        root = _copy_schema_2_fixture(tmp_path)
        service = ProjectService()

        service.save_project(service.load_project(root))

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        stored = json.loads(
            (root / "entities" / "sites" / f"{_SCHEMA_2_RELAXED_SITE_ID}.json").read_text()
        )
        assert "fractional_position" not in stored
        assert "cartesian_position" not in stored
        assert stored["initial_fractional_position"] == [0.1, 0.2, 0.3]
        assert stored["relaxed_fractional_position"] == [0.15, 0.25, 0.35]

        reloaded = ProjectService().load_project(root)
        assert reloaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert reloaded.sites[
            _SCHEMA_2_RELAXED_SITE_ID
        ].relaxed_fractional_position == pytest.approx([0.15, 0.25, 0.35])
        assert reloaded.sites[
            _SCHEMA_2_STAGED_SITE_ID
        ].initial_fractional_position == pytest.approx([0.5, 0.5, 0.5])

    def test_schema_3_project_loads_with_magnetic_field_results_as_result_records(
        self,
        tmp_path: Path,
    ) -> None:
        root = _copy_schema_3_fixture(tmp_path)

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        page = magnetic_field_results(loaded, MAGNETIC_FIELD_PAGE_OWNER)
        assert [record.result_type for record in page] == [MAGNETIC_FIELD_RESULT_TYPE]
        assert page[0].calculation_run_id is None
        assert page[0].data["results"][0]["total_T"] == [0.1, 0.2, 0.3]
        workspace = {
            record.result_type for record in magnetic_field_results(loaded, _SCHEMA_3_WORKSPACE_ID)
        }
        assert workspace == {MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE, NUCLEAR_RELAXATION_RESULT_TYPE}
        assert "magnetic_field_form" not in loaded.ui_state
        assert "magnetic_field_workspaces" not in loaded.ui_state
        by_legacy = {row.legacy_owner: row for row in loaded.magnetic_field_rows.values()}
        assert {MAGNETIC_FIELD_PAGE_OWNER, _SCHEMA_3_WORKSPACE_ID} <= set(by_legacy)
        assert attach_magnetic_field_results(loaded, _SCHEMA_3_WORKSPACE_ID, {})[
            "nuclear_relaxation_results"
        ] == {"mode": "zero_field_powder", "sigma_us_inv": 0.4}

    def test_schema_3_project_is_persisted_with_result_records_by_the_next_save(
        self, tmp_path: Path
    ) -> None:
        root = _copy_schema_3_fixture(tmp_path)
        service = ProjectService()
        loaded = service.load_project(root)
        record_ids = {record.id for record in magnetic_field_results(loaded)}

        service.save_project(loaded)

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        state = json.loads((root / "state.json").read_text())
        assert "magnetic_field_form" not in state
        assert "magnetic_field_workspaces" not in state
        assert {path.stem for path in (root / "entities" / "results").glob("*.json")} == {
            str(record_id) for record_id in record_ids
        }

        reloaded = ProjectService().load_project(root)
        assert {record.id for record in magnetic_field_results(reloaded)} == record_ids
        by_legacy = {row.legacy_owner: row for row in reloaded.magnetic_field_rows.values()}
        assert {MAGNETIC_FIELD_PAGE_OWNER, _SCHEMA_3_WORKSPACE_ID} <= set(by_legacy)

    def test_schema_4_project_loads_with_dipolar_tensors_in_tesla_per_mu_b(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "schema_v4.mufinder"
        shutil.copytree(_SCHEMA_4_FIXTURE, root)

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert _schema_4_tensor(loaded) == [
            pytest.approx(row, abs=1e-4) for row in _SCHEMA_4_TENSOR_T_PER_MUB
        ]

    def test_schema_4_project_tensor_is_converted_once_across_save_and_reload(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "schema_v4.mufinder"
        shutil.copytree(_SCHEMA_4_FIXTURE, root)
        service = ProjectService()

        service.save_project(service.load_project(root))

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        stored = _schema_4_tensor(root)
        assert stored == [pytest.approx(row, abs=1e-4) for row in _SCHEMA_4_TENSOR_T_PER_MUB]
        assert _schema_4_tensor(ProjectService().load_project(root)) == stored

    @pytest.mark.parametrize(
        "retry", ["reload", "interrupted_reload", "same_session", "fresh_service"]
    )
    def test_interrupted_migrating_save_converts_each_tensor_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: str
    ) -> None:
        resource = pytest.importorskip("resource")
        root = tmp_path / "interrupted.mufinder"
        shutil.copytree(_SCHEMA_4_FIXTURE, root)
        store = ProjectStore(root)
        payload = store.read_json(root / "entities" / "results" / f"{_SCHEMA_4_TENSOR_ID}.json")
        second_id = "6b6c7d8e-9f0a-4b1c-8d2e-3f4a5b6c7d8e"
        payload["id"] = second_id
        store.write_entity("results", second_id, payload)
        service = ProjectService()
        document = service.load_project(root)
        expected = {key: to_jsonable(value) for key, value in document.results.items()}
        write_entity = ProjectStore.write_entity

        def short_write(self, entity_type, entity_id, payload):
            if entity_id != second_id:
                return write_entity(self, entity_type, entity_id, payload)
            soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            resource.setrlimit(resource.RLIMIT_FSIZE, (16, hard))
            try:
                return write_entity(self, entity_type, entity_id, payload)
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

        with monkeypatch.context() as failing:
            failing.setattr(ProjectStore, "write_entity", short_write)
            with pytest.raises(OSError):
                service.save_project(document)
            if retry == "interrupted_reload":
                with pytest.raises(OSError, match="Cannot finish migration save"):
                    ProjectService().load_project(root)

        assert (root / JOURNAL_NAME).exists()

        # One tensor reached disk and one did not. Reload must finish the same
        # converted snapshot, without either skipping or repeating the conversion.
        assert (
            _schema_4_tensor(root)
            == expected[UUID(_SCHEMA_4_TENSOR_ID)]["data"]["results"][0]["dipolar_tensor_T_per_muB"]
        )
        if retry in {"same_session", "fresh_service"}:
            document.project.name = "Edited after interruption"
            document.results[UUID(_SCHEMA_4_TENSOR_ID)].data["edited"] = True
            expected = {key: to_jsonable(value) for key, value in document.results.items()}
            (service if retry == "same_session" else ProjectService()).save_project(document)
        reopened = ProjectService().load_project(root)
        if retry in {"same_session", "fresh_service"}:
            assert reopened.project.name == "Edited after interruption"
        assert not (root / JOURNAL_NAME).exists()
        assert {key: to_jsonable(value) for key, value in reopened.results.items()} == expected
        assert {
            key: to_jsonable(value)
            for key, value in ProjectService().load_project(root).results.items()
        } == expected

    @pytest.mark.parametrize("failure", ["entity", "state", "manifest", "cleanup"])
    def test_interrupted_state_to_results_migration_recovers_one_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        root = _copy_schema_3_fixture(tmp_path)
        service = ProjectService()
        document = service.load_project(root)
        expected = {key: to_jsonable(value) for key, value in document.results.items()}
        write_json, unlink = ProjectStore.write_json, Path.unlink

        def fail_write(self, path, payload):
            if (
                (failure == "entity" and path.parent.name == "results")
                or (failure == "state" and path == self.state_path)
                or (failure == "manifest" and path == self.project_manifest_path)
            ):
                raise OSError("interrupted")
            return write_json(self, path, payload)

        def fail_unlink(self, *args, **kwargs):
            if failure == "cleanup" and self.name == JOURNAL_NAME:
                raise OSError("interrupted")
            return unlink(self, *args, **kwargs)

        with monkeypatch.context() as failing:
            failing.setattr(ProjectStore, "write_json", fail_write)
            failing.setattr(Path, "unlink", fail_unlink)
            with pytest.raises(OSError, match="interrupted"):
                service.save_project(document)

        reopened = ProjectService().load_project(root)
        assert {key: to_jsonable(value) for key, value in reopened.results.items()} == expected
        assert reopened.ui_state == document.ui_state
        assert not (root / JOURNAL_NAME).exists()

    def test_schema_5_project_loads_with_relaxed_spins_read_from_the_out_cell(
        self,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "schema_v5.mufinder"
        shutil.copytree(_SCHEMA_5_FIXTURE, root)

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert loaded.structures[_SCHEMA_5_RELAXED_ID].properties["atomic_spins"] == [2.2, 2.2]

    def test_schema_5_project_keeps_its_relaxed_spins_across_save_and_reload(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "schema_v5.mufinder"
        shutil.copytree(_SCHEMA_5_FIXTURE, root)
        service = ProjectService()

        service.save_project(service.load_project(root))
        # The job files are gone: the saved spins, not a second backfill, must carry them.
        shutil.rmtree(root / "files")

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        reloaded = ProjectService().load_project(root)
        assert reloaded.structures[_SCHEMA_5_RELAXED_ID].properties["atomic_spins"] == [2.2, 2.2]

    def test_schema_6_job_states_migrate_to_four_states(self, tmp_path: Path) -> None:
        root = tmp_path / "schema_v6.mufinder"
        shutil.copytree(_SCHEMA_6_JOB_STATES_FIXTURE, root)
        stored = _schema_6_job_payloads(root)

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert {payload["status"] for payload in stored.values()} >= {
            "defined",
            "submitting",
            "queued",
            "running",
            "retrieving",
            "completed",
            "stopped",
            "failed",
            "cancelled",
        }
        for job_id, payload in stored.items():
            job = loaded.jobs[UUID(job_id)]
            expected = legacy_job_state(payload["status"], payload["failure_reason"])
            assert (job.status, job.activity, job.end_reason) == (
                expected["status"],
                expected["activity"],
                expected["end_reason"],
            ), payload["label"]
            assert job.error_message == payload["error_message"]
            assert job.remote_job_id == payload["remote_job_id"]
        assert {run.status for run in loaded.runs.values()} == {
            JobStatus.ACTIVE,
            JobStatus.COMPLETED,
            JobStatus.ENDED,
        }

    def test_schema_6_job_states_survive_save_and_reload(self, tmp_path: Path) -> None:
        root = tmp_path / "schema_v6.mufinder"
        shutil.copytree(_SCHEMA_6_JOB_STATES_FIXTURE, root)
        service = ProjectService()
        migrated = service.load_project(root)

        service.save_project(migrated)

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        for payload in _schema_6_job_payloads(root).values():
            assert "failure_reason" not in payload
            assert payload["status"] in {"defined", "active", "completed", "ended"}
        reloaded = ProjectService().load_project(root)
        assert {job_id: to_jsonable(job) for job_id, job in reloaded.jobs.items()} == {
            job_id: to_jsonable(job) for job_id, job in migrated.jobs.items()
        }
        assert {run_id: to_jsonable(run) for run_id, run in reloaded.runs.items()} == {
            run_id: to_jsonable(run) for run_id, run in migrated.runs.items()
        }

    def test_schema_7_uep_searches_load_as_results_with_the_groups_main_showed(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.uep_results import uep_batch_search, uep_batch_searches

        root = tmp_path / "schema_v7.mufinder"
        shutil.copytree(_SCHEMA_7_UEP_FIXTURE, root)
        stored = json.loads((root / "state.json").read_text())["uep_analysis_states"]

        loaded = ProjectService().load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        first, second = uep_batch_searches(loaded)
        # The grouped search moves as it was saved: sites, energies, groups and log.
        assert first.source_job_id == _UEP_JOBS[0]
        assert first.results == stored[_UEP_JOBS[0]]["batch_results"]
        assert first.grouping == stored[_UEP_JOBS[0]]["batch_summary_data"]
        # Loading words the log as the window shows it, as it did before the move.
        assert (
            first.log.splitlines()[:-1] == stored[_UEP_JOBS[0]]["batch_summary_text"].splitlines()
        )
        assert first.log.endswith("Run the search again to compute them.")
        assert first.settings["batch_count"] == 3
        # The search saved before grouping existed keeps its sites and is grouped on load.
        assert second.results == stored[_UEP_JOBS[1]]["batch_results"]
        assert [cluster["size"] for cluster in second.grouping["clusters"]] == [2]
        assert uep_batch_search(loaded, UUID(_UEP_JOBS[2])) is None
        assert all(result.result_type != "uep_potential_grid" for result in loaded.results.values())
        record = loaded.results[first.result_id]
        assert record.calculation_run_id == _UEP_FIRST_RUN
        states = loaded.ui_state["uep_analysis_states"]
        assert "batch_results" not in states[_UEP_JOBS[0]]
        assert "mesh" not in states[_UEP_JOBS[0]]["isosurface_layers"][0]
        assert "sample" not in states[_UEP_JOBS[0]]["slice_planes"][0]
        assert "probe_point" not in states[_UEP_JOBS[0]]
        assert "potential_grid" not in states[_UEP_JOBS[1]]
        assert states[_UEP_JOBS[2]] == {"gw_factor": 4.0, "current_tab": 0}
        assert states[_UEP_UNREAD_STATE] == stored[_UEP_UNREAD_STATE]

    def test_schema_7_uep_searches_survive_save_and_reload_and_a_second_save_changes_nothing(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.uep_results import uep_batch_searches

        root = tmp_path / "schema_v7.mufinder"
        shutil.copytree(_SCHEMA_7_UEP_FIXTURE, root)
        service = ProjectService()
        migrated = service.load_project(root)

        service.save_project(migrated)

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        assert not (
            root / "entities" / "results" / "6d0c4c1e-0000-4000-8000-000000000031.json"
        ).exists()
        files = {path: path.read_bytes() for path in [root / "state.json", *root.rglob("*.json")]}
        reloaded = service.load_project(root)
        assert uep_batch_searches(reloaded) == uep_batch_searches(migrated)
        assert reloaded.ui_state == migrated.ui_state
        service.save_project(reloaded)
        changed = [
            path.name
            for path in files
            if path.name != "project.json" and path.read_bytes() != files[path]
        ]
        assert changed == []

    def test_schema_8_analysis_workspaces_and_summary_migrate_on_load(self, tmp_path: Path) -> None:
        from mufinder.persistence.migrations import (
            ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY,
            LEGACY_ANALYSIS_WORKSPACES_KEY,
            LEGACY_MUON_SITES_SUMMARY_KEY,
            RELAXATION_ANALYSIS_VIEW_STATES_KEY,
            workspace_uuid_from_raw,
        )
        from mufinder.services.analysis_workspaces import analysis_workspaces
        from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots

        root = tmp_path / "schema_v8.mufinder"
        shutil.copytree(_SCHEMA_8_ANALYSIS_FIXTURE, root)
        service = ProjectService()

        loaded = service.load_project(root)

        remapped_id = str(workspace_uuid_from_raw("ws-legacy-muonium"))
        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert service.unsaved_changes(loaded) is UnsavedChanges.TIDYING
        assert LEGACY_ANALYSIS_WORKSPACES_KEY not in loaded.ui_state
        assert LEGACY_MUON_SITES_SUMMARY_KEY not in loaded.ui_state
        assert loaded.ui_state[ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY] == remapped_id
        assert "downstream_show_every_relaxed_site" not in loaded.ui_state
        assert loaded.ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] == {
            _SCHEMA_8_FIRST_WS_ID: {
                "show_shifted_positions": True,
                "viewer_state": {"zoom": 1.25},
                "displacement_state": {"mode": "radial"},
            }
        }
        workspaces = analysis_workspaces(loaded)
        assert [(ws["id"], ws["name"]) for ws in workspaces] == [
            (_SCHEMA_8_FIRST_WS_ID, "Positive muon analysis"),
            (remapped_id, "Muonium analysis"),
        ]
        assert workspaces[0]["show_shifted_positions"] is True
        assert workspaces[0]["viewer_state"] == {"zoom": 1.25}
        assert workspaces[0]["displacement_state"] == {"mode": "radial"}
        assert workspaces[1]["show_shifted_positions"] is False
        snapshots = muon_sites_summary_snapshots(loaded)
        assert snapshots["positive_muon"]["workspace_id"] == _SCHEMA_8_FIRST_WS_ID
        assert snapshots["muonium"]["workspace_id"] == remapped_id

    def test_schema_8_analysis_workspaces_survive_save_reload_and_clean_second_save(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.persistence.json_store import ProjectStore
        from mufinder.services.analysis_workspaces import analysis_workspaces
        from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots

        root = tmp_path / "schema_v8.mufinder"
        shutil.copytree(_SCHEMA_8_ANALYSIS_FIXTURE, root)
        service = ProjectService()
        migrated = service.load_project(root)

        service.save_project(migrated)

        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        assert (
            root / "entities" / "analysis_workspaces" / f"{_SCHEMA_8_FIRST_WS_ID}.json"
        ).exists()
        state_on_disk = json.loads((root / "state.json").read_text())
        assert "relaxation_analysis_workspaces" not in state_on_disk
        assert "muon_sites_summary_snapshots" not in state_on_disk
        files = {path: path.read_bytes() for path in [root / "state.json", *root.rglob("*.json")]}

        reloaded = service.load_project(root)
        assert service.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert analysis_workspaces(reloaded) == analysis_workspaces(migrated)
        assert muon_sites_summary_snapshots(reloaded) == muon_sites_summary_snapshots(migrated)
        assert reloaded.ui_state == migrated.ui_state

        written_entities: list[tuple[str, str]] = []
        written_json_paths: list[Path] = []
        original_write_entity = ProjectStore.write_entity
        original_write_json = ProjectStore.write_json

        def spy_write_entity(self, entity_type: str, entity_id: str, payload: dict):
            written_entities.append((entity_type, entity_id))
            return original_write_entity(self, entity_type, entity_id, payload)

        def spy_write_json(self, path: Path, payload: dict):
            written_json_paths.append(path)
            return original_write_json(self, path, payload)

        monkeypatch.setattr(ProjectStore, "write_entity", spy_write_entity)
        monkeypatch.setattr(ProjectStore, "write_json", spy_write_json)

        service.save_project(reloaded)

        assert written_entities == []
        assert written_json_paths == [root / "project.json"]
        changed = [
            path.name
            for path in files
            if path.name != "project.json" and path.read_bytes() != files[path]
        ]
        assert changed == []

    def test_schema_9_project_with_legacy_ui_state_fallback_merges_and_cleans_on_save(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.analysis_workspaces import (
            analysis_workspaces,
            default_workspace_state,
            set_analysis_workspaces,
        )
        from mufinder.services.muon_sites_summary import (
            muon_sites_summary_snapshots,
            store_muon_sites_summary_snapshot,
        )

        service, doc, host = _document_with_host(tmp_path)
        existing_ws = with_one_cluster(
            default_workspace_state(
                name="Durable positive",
                charge_state=POSITIVE_MUON_CHARGE_STATE,
                host_structure_id=host.id,
                job_ids=[],
            )
        )
        set_analysis_workspaces(doc, [existing_ws])
        store_muon_sites_summary_snapshot(
            doc,
            POSITIVE_MUON_CHARGE_STATE,
            {"workspace_id": existing_ws["id"], "host_structure_id": str(host.id), "sites": []},
        )
        service.save_project(doc)
        assert service.unsaved_changes(doc) is UnsavedChanges.NONE

        # Editing muon_sites_summary dirties the manifest hash directly.
        store_muon_sites_summary_snapshot(
            doc,
            POSITIVE_MUON_CHARGE_STATE,
            {
                "workspace_id": existing_ws["id"],
                "workspace_name": "Renamed",
                "host_structure_id": str(host.id),
            },
        )
        assert service.unsaved_changes(doc) is UnsavedChanges.ROUTINE
        service.save_project(doc)

        # Simulate an older pre-schema-9 build writing legacy ui_state keys on top of schema 9.
        extra_ws = with_one_cluster(
            default_workspace_state(
                name="Legacy muonium",
                charge_state=MUONIUM_CHARGE_STATE,
                host_structure_id=host.id,
                job_ids=[],
            )
        )
        state_path = doc.project_root / "state.json"
        state_payload = json.loads(state_path.read_text())
        state_payload["relaxation_analysis_workspaces"] = [extra_ws]
        state_payload["muon_sites_summary_snapshots"] = {
            POSITIVE_MUON_CHARGE_STATE: {"workspace_id": "stale", "sites": []},
            MUONIUM_CHARGE_STATE: {
                "workspace_id": extra_ws["id"],
                "host_structure_id": str(host.id),
                "sites": [{"cluster_index": 2}],
            },
        }
        state_path.write_text(json.dumps(state_payload))

        loaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(loaded) is UnsavedChanges.TIDYING
        assert [ws["name"] for ws in analysis_workspaces(loaded)] == [
            "Durable positive",
            "Legacy muonium",
        ]
        snapshots = muon_sites_summary_snapshots(loaded)
        # Existing manifest key was preserved; missing charge-state key was merged.
        assert snapshots[POSITIVE_MUON_CHARGE_STATE]["workspace_id"] == existing_ws["id"]
        assert snapshots[MUONIUM_CHARGE_STATE]["workspace_id"] == extra_ws["id"]

        service.save_project(loaded)
        reloaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert [ws["name"] for ws in analysis_workspaces(reloaded)] == [
            "Durable positive",
            "Legacy muonium",
        ]
        assert set(muon_sites_summary_snapshots(reloaded)) == {
            POSITIVE_MUON_CHARGE_STATE,
            MUONIUM_CHARGE_STATE,
        }

    def test_already_v9_project_with_legacy_ui_state_uses_migration_journal_on_save(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mufinder.services.project_service as project_service_module
        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.analysis_workspaces import default_workspace_state

        service, doc, host = _document_with_host(tmp_path)
        service.save_project(doc)
        assert json.loads((doc.project_root / "project.json").read_text())["schema_version"] == (
            PROJECT_SCHEMA_VERSION
        )

        legacy_ws = default_workspace_state(
            name="Legacy on v9",
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            host_structure_id=host.id,
            job_ids=[],
        )
        state_path = doc.project_root / "state.json"
        state_path.write_text(json.dumps({"relaxation_analysis_workspaces": [legacy_ws]}))

        journal_calls: list[dict] = []
        original_snapshot = project_service_module.save_migration_snapshot

        def spy_snapshot(store, plan):
            journal_calls.append(plan)
            return original_snapshot(store, plan)

        monkeypatch.setattr(project_service_module, "save_migration_snapshot", spy_snapshot)

        loaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(loaded) is UnsavedChanges.TIDYING
        service.save_project(loaded)

        assert len(journal_calls) == 1
        assert legacy_ws["id"] in journal_calls[0]["entities"]["analysis_workspaces"]
        assert journal_calls[0]["state"] is not None
        assert "relaxation_analysis_workspaces" not in journal_calls[0]["state"]
        assert not (doc.project_root / JOURNAL_NAME).exists()

        # Also verify a fresh ProjectService saving a migrated-on-load document uses the journal.
        state_path.write_text(
            json.dumps(
                {
                    "muon_sites_summary_snapshots": {
                        POSITIVE_MUON_CHARGE_STATE: {
                            "workspace_id": legacy_ws["id"],
                            "host_structure_id": str(host.id),
                            "sites": [],
                        }
                    }
                }
            )
        )
        loaded_again = ProjectService().load_project(doc.project_root)
        ProjectService().save_project(loaded_again)
        assert len(journal_calls) == 2

    def test_schema_10_magnetic_fields_fixture_migrates_and_round_trips(
        self, tmp_path: Path
    ) -> None:
        from mufinder.services.magnetic_field_rows import (
            MagneticFieldRowStatus,
            list_magnetic_field_rows,
            magnetic_field_row_status,
        )
        from mufinder.services.magnetic_samples import list_samples
        from mufinder.services.magnetic_structures import list_magnetic_structures

        root = tmp_path / "schema_v10.mufinder"
        shutil.copytree(_SCHEMA_10_MAGNETIC_FIXTURE, root)
        service = ProjectService()

        loaded = service.load_project(root)

        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION
        assert service.unsaved_changes(loaded) is UnsavedChanges.TIDYING
        assert len(list_magnetic_structures(loaded)) == 1
        assert len(list_samples(loaded)) == 2
        rows = list_magnetic_field_rows(loaded)
        assert len(rows) == 2
        by_legacy = {row.legacy_owner: row for row in rows}
        assert by_legacy[MAGNETIC_FIELD_PAGE_OWNER].include_distortion is False
        assert by_legacy["ws-ellipsoid"].include_distortion is False
        assert (
            magnetic_field_row_status(loaded, by_legacy[MAGNETIC_FIELD_PAGE_OWNER])
            == MagneticFieldRowStatus.COMPLETED
        )
        assert (
            magnetic_field_row_status(loaded, by_legacy["ws-ellipsoid"])
            == MagneticFieldRowStatus.COMPLETED
        )

        service.save_project(loaded)
        assert (
            json.loads((root / "project.json").read_text())["schema_version"]
            == PROJECT_SCHEMA_VERSION
        )
        assert len(list((root / "entities" / "magnetic_structures").glob("*.json"))) == 1
        assert len(list((root / "entities" / "magnetic_samples").glob("*.json"))) == 2
        assert len(list((root / "entities" / "magnetic_field_rows").glob("*.json"))) == 2

        reloader = ProjectService()
        reloaded = reloader.load_project(root)
        assert reloader.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert reloader.validate_document(reloaded) == []
        assert to_jsonable(reloaded.magnetic_structures) == to_jsonable(loaded.magnetic_structures)
        assert to_jsonable(reloaded.magnetic_samples) == to_jsonable(loaded.magnetic_samples)
        assert to_jsonable(reloaded.magnetic_field_rows) == to_jsonable(loaded.magnetic_field_rows)
        for row in list_magnetic_field_rows(reloaded):
            assert magnetic_field_row_status(reloaded, row) == MagneticFieldRowStatus.COMPLETED

    def test_analysis_workspace_with_missing_or_invalid_created_at_persists_backfill_on_save(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.analysis_workspaces import (
            default_workspace_state,
            set_analysis_workspaces,
        )

        service, doc, host = _document_with_host(tmp_path)
        first = default_workspace_state(
            name="Missing timestamp",
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            host_structure_id=host.id,
            job_ids=[],
        )
        second = default_workspace_state(
            name="Invalid timestamp",
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            host_structure_id=host.id,
            job_ids=[],
        )
        set_analysis_workspaces(doc, [first, second])
        service.save_project(doc)

        first_path = doc.project_root / "entities" / "analysis_workspaces" / f"{first['id']}.json"
        second_path = doc.project_root / "entities" / "analysis_workspaces" / f"{second['id']}.json"
        first_payload = json.loads(first_path.read_text())
        first_payload.pop("created_at", None)
        first_path.write_text(json.dumps(first_payload))
        second_payload = json.loads(second_path.read_text())
        second_payload["created_at"] = "not-a-date"
        second_path.write_text(json.dumps(second_payload))

        loaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(loaded) is UnsavedChanges.TIDYING
        backfilled = {ws_id: ws.created_at for ws_id, ws in loaded.analysis_workspaces.items()}

        service.save_project(loaded)
        assert "created_at" in json.loads(first_path.read_text())
        assert json.loads(second_path.read_text())["created_at"] != "not-a-date"

        reloaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert {
            ws_id: ws.created_at for ws_id, ws in reloaded.analysis_workspaces.items()
        } == backfilled

    def test_uppercase_workspace_id_missing_created_at_is_backfilled_and_persisted(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.analysis_workspaces import (
            default_workspace_state,
            set_analysis_workspaces,
        )

        service, doc, host = _document_with_host(tmp_path)
        ws = default_workspace_state(
            name="Uppercase ID",
            charge_state=POSITIVE_MUON_CHARGE_STATE,
            host_structure_id=host.id,
            job_ids=[],
        )
        set_analysis_workspaces(doc, [ws])
        service.save_project(doc)

        ws_path = doc.project_root / "entities" / "analysis_workspaces" / f"{ws['id']}.json"
        payload = json.loads(ws_path.read_text())
        payload["id"] = str(ws["id"]).upper()
        payload.pop("created_at", None)
        ws_path.write_text(json.dumps(payload))

        loaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(loaded) is UnsavedChanges.TIDYING
        backfilled = loaded.analysis_workspaces[UUID(ws["id"])].created_at

        service.save_project(loaded)
        reloaded = service.load_project(doc.project_root)
        assert service.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert reloaded.analysis_workspaces[UUID(ws["id"])].created_at == backfilled

    def test_fresh_service_journals_v9_ref_remapping_without_retired_top_level_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mufinder.services.project_service as project_service_module
        from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE
        from mufinder.persistence.migrations import workspace_uuid_from_raw
        from mufinder.services.analysis_workspaces import (
            default_workspace_state,
            set_analysis_workspaces,
        )

        service, doc, host = _document_with_host(tmp_path)
        canonical_id = str(workspace_uuid_from_raw("ws-mu"))
        ws = {
            **with_one_cluster(
                default_workspace_state(
                    name="Muonium",
                    charge_state=MUONIUM_CHARGE_STATE,
                    host_structure_id=host.id,
                    job_ids=[],
                )
            ),
            "id": canonical_id,
        }
        set_analysis_workspaces(doc, [ws])
        # A pin an older build saved under the workspace's legacy id, which loading remaps.
        doc.project.muon_sites_summary = {
            MUONIUM_CHARGE_STATE: {"workspace_id": "ws-mu", "host_structure_id": str(host.id)}
        }
        service.save_project(doc)

        journal_calls: list[dict] = []
        original_snapshot = project_service_module.save_migration_snapshot

        def spy_snapshot(store, plan):
            journal_calls.append(plan)
            return original_snapshot(store, plan)

        monkeypatch.setattr(project_service_module, "save_migration_snapshot", spy_snapshot)

        loaded = ProjectService().load_project(doc.project_root)
        assert loaded.pending_migration_save is True
        assert (
            loaded.project.muon_sites_summary[MUONIUM_CHARGE_STATE]["workspace_id"] == canonical_id
        )

        # Saving via a brand-new ProjectService instance still routes through the journal.
        fresh = ProjectService()
        fresh.save_project(loaded)
        assert len(journal_calls) == 1
        assert loaded.pending_migration_save is False

    def test_future_schema_version_bypasses_legacy_move_and_migration_journal(
        self, tmp_path: Path
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)
        service.save_project(doc)

        manifest_path = doc.project_root / "project.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["schema_version"] = PROJECT_SCHEMA_VERSION + 1
        manifest_path.write_text(json.dumps(manifest))

        state_path = doc.project_root / "state.json"
        state_path.write_text(json.dumps({"relaxation_analysis_workspaces": []}))

        loaded = service.load_project(doc.project_root)
        assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION + 1
        assert loaded.pending_migration_save is False
        assert "relaxation_analysis_workspaces" in loaded.ui_state

        service.save_project(loaded)
        assert json.loads(manifest_path.read_text())["schema_version"] == PROJECT_SCHEMA_VERSION + 1


def _registration_snapshot(document, definition, placeholders: dict[str, str]) -> dict:
    """Return the definition and its provenance record as JSON-ready data.

    Generated ids and timestamps are dropped, and the ids a test knows are
    replaced by ``placeholders`` so the snapshot is stable across runs.
    """

    record = document.provenance[-1]
    payload = {
        "definition": {
            key: value
            for key, value in to_jsonable(definition).items()
            if key not in {"id", "created_at"}
        },
        "provenance": {
            key: value
            for key, value in to_jsonable(record).items()
            if key not in {"id", "timestamp"}
        },
    }
    text = json.dumps(payload)
    for identifier, name in {str(definition.id): "<definition>", **placeholders}.items():
        text = text.replace(identifier, name)
    return json.loads(text)


_REGISTRATION_SNAPSHOTS: dict[str, dict] = {
    "cutoff": {
        "definition": {
            "workflow_stage": "convergence_cutoff",
            "calc_type": "castep_convergence_cutoff",
            "parameters": {
                "configuration": {
                    "sweep_values": [300.0, 360.0],
                    "shift": {"value": 0.5, "unit": "eV"},
                },
                "output_directory": "files/cutoff",
                "job_ids_by_cutoff": {"300": "<job>"},
                "simulation_cell_mode": "saved_supercell",
                "supercell_source_workflow": "muon_relaxation",
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": [],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_convergence_cutoff",
            "workflow_stage": "convergence_cutoff",
            "actor": "user",
            "description": "Configured cutoff convergence with 2 cutoff values",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {
                    "sweep_values": [300.0, 360.0],
                    "shift": {"value": 0.5, "unit": "eV"},
                },
                "output_directory": "files/cutoff",
                "job_ids_by_cutoff": {"300": "<job>"},
                "simulation_cell_mode": "saved_supercell",
                "supercell_source_workflow": "muon_relaxation",
            },
            "input_entity_ids": ["<host>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
    "kpoint": {
        "definition": {
            "workflow_stage": "convergence_kpoint",
            "calc_type": "castep_convergence_kpoint",
            "parameters": {
                "configuration": {"sweep_values": [[2, 2, 2], [4, 4, 4], [6, 6, 6]]},
                "output_directory": str(Path("/tmp/definitely/outside/root")),
                "job_ids_by_grid": {},
                "simulation_cell_mode": "unit_cell",
                "supercell_source_workflow": None,
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": [],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_convergence_kpoint",
            "workflow_stage": "convergence_kpoint",
            "actor": "user",
            "description": "Configured k-point convergence with 3 grid values",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {"sweep_values": [[2, 2, 2], [4, 4, 4], [6, 6, 6]]},
                "output_directory": str(Path("/tmp/definitely/outside/root")),
                "job_ids_by_grid": {},
                "simulation_cell_mode": "unit_cell",
                "supercell_source_workflow": None,
            },
            "input_entity_ids": ["<host>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
    "pristine": {
        "definition": {
            "workflow_stage": "pristine_relaxation",
            "calc_type": "castep_pristine_relaxation",
            "parameters": {
                "configuration": {"rows": [{"label": "a"}]},
                "output_directory": "pristine",
                "job_ids_by_label": {"a": "<job>"},
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": [],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_pristine_relaxation",
            "workflow_stage": "pristine_relaxation",
            "actor": "user",
            "description": "Configured pristine relaxation with 1 job row",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {"rows": [{"label": "a"}]},
                "output_directory": "pristine",
                "job_ids_by_label": {"a": "<job>"},
            },
            "input_entity_ids": ["<host>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
    "muon": {
        "definition": {
            "workflow_stage": "muon_relaxation",
            "calc_type": "castep_muon_relaxation",
            "parameters": {
                "configuration": {"rows": [{"site_id": "<site>"}, {"site_id": "bad"}, "x"]},
                "output_directory": "muon",
                "job_ids_by_label": {},
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": ["<site>"],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_muon_relaxation",
            "workflow_stage": "muon_relaxation",
            "actor": "user",
            "description": "Configured muon relaxation with 3 job rows",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {"rows": [{"site_id": "<site>"}, {"site_id": "bad"}, "x"]},
                "output_directory": "muon",
                "job_ids_by_label": {},
            },
            "input_entity_ids": ["<host>", "<site>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
    "uep": {
        "definition": {
            "workflow_stage": "uep",
            "calc_type": "castep_uep_source",
            "parameters": {
                "configuration": {"rows": [{"label": "a"}, {"label": "b"}]},
                "output_directory": str(Path("/tmp/definitely/outside/root")),
                "job_ids_by_label": {"a": "<job>"},
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": [],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_uep",
            "workflow_stage": "uep",
            "actor": "user",
            "description": "Configured UEP source workflow with 2 job rows",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {"rows": [{"label": "a"}, {"label": "b"}]},
                "output_directory": str(Path("/tmp/definitely/outside/root")),
                "job_ids_by_label": {"a": "<job>"},
            },
            "input_entity_ids": ["<host>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
    "quantum": {
        "definition": {
            "workflow_stage": "quantum_corrections",
            "calc_type": "castep_quantum_phonon_set",
            "parameters": {
                "configuration": {
                    "phonon_job_ids_by_label": ["not", "a", "mapping"],
                    "job_seed_names_by_label": {"S1": "quantum_S1"},
                },
                "output_directory": "quantum",
                "job_ids_by_label": {"S1": "<job>"},
                "phonon_job_ids_by_label": {},
                "job_seed_names_by_label": {"S1": "quantum_S1"},
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": ["<site>"],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_quantum_corrections",
            "workflow_stage": "quantum_corrections",
            "actor": "user",
            "description": "Configured Quantum Corrections with 1 relaxed site",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {
                    "phonon_job_ids_by_label": ["not", "a", "mapping"],
                    "job_seed_names_by_label": {"S1": "quantum_S1"},
                },
                "output_directory": "quantum",
                "job_ids_by_label": {"S1": "<job>"},
            },
            "input_entity_ids": ["<host>", "<site>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
    "neb": {
        "definition": {
            "workflow_stage": "energy_barriers",
            "calc_type": "castep_nudged_elastic_band_set",
            "parameters": {
                "configuration": {"method": "NEB"},
                "output_directory": "neb",
                "job_ids_by_label": {},
            },
            "input_structure_ids": ["<host>"],
            "input_site_ids": ["<site>"],
            "custom_param_text": None,
        },
        "provenance": {
            "action": "configure_energy_barriers",
            "workflow_stage": "energy_barriers",
            "actor": "user",
            "description": "Configured Energy Barriers NEB with 1 relaxed site",
            "parameters": {
                "calculation_definition_id": "<definition>",
                "configuration": {"method": "NEB"},
                "output_directory": "neb",
                "job_ids_by_label": {},
            },
            "input_entity_ids": ["<host>", "<site>"],
            "output_entity_ids": ["<definition>"],
            "job_id": None,
        },
    },
}


# ---------------------------------------------------------------------------
# Active host structure switching
# ---------------------------------------------------------------------------


def _make_doc(tmp_path: Path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "proj.mufinder", "Test")
    return service, doc


def _supercell_structure(
    parent_id, stage: WorkflowStage = WorkflowStage.MUON_RELAXATION
) -> Structure:
    return Structure(
        label="Supercell",
        origin="supercell",
        lattice_vectors=[[20.0, 0, 0], [0, 20.0, 0], [0, 0, 20.0]],
        species=["O", "Si", "O"],
        fractional_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
        parent_structure_id=parent_id,
        properties={
            "supercell_asset": {
                "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                "owner_workflow_stage": stage.value,
                "source_asset_structure_id": None,
            }
        },
    )


def _completed_result(
    structure_id, convergence_achieved: bool | None = True
) -> tuple[CalculationRun, Result]:
    run = CalculationRun(
        status=JobStatus.COMPLETED,
        convergence_achieved=convergence_achieved,
    )
    result = Result(
        calculation_run_id=run.id,
        result_type="castep_pristine_relaxation",
        derived_structure_ids=[structure_id],
    )
    run.result_id = result.id
    return run, result


def _relaxed_host_of_row(
    service, doc, row_label: str, *, prefix: str = "pristine_relax"
) -> Structure:
    """A converged relaxed host from the pristine relaxation job of row ``row_label``."""

    return add_relaxed_host(
        doc, row_label, prefix=prefix, created_at=datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
    )


class TestProjectServiceDefinitionsHostsAndValidation:
    def test_register_convergence_kpoint_definition_records_the_simulation_cell(
        self, tmp_path: Path
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        # An output directory outside the project root is stored as an absolute path.
        outside = Path("/tmp/definitely/outside/root")

        definition = service.register_convergence_kpoint_definition(
            doc,
            host_structure_id=host.id,
            parameters={"sweep_values": [[2, 2, 2], [4, 4, 4]]},
            output_directory=outside,
            job_ids_by_grid={"2 2 2": "j1"},
            simulation_cell_mode="saved_supercell",
            supercell_source_workflow="convergence_cutoff",
        )

        assert definition.workflow_stage == WorkflowStage.CONVERGENCE_KPOINT
        assert definition.input_structure_ids == [host.id]
        assert definition.parameters["output_directory"] == str(outside)
        assert definition.parameters["job_ids_by_grid"] == {"2 2 2": "j1"}
        assert definition.parameters["simulation_cell_mode"] == "saved_supercell"

    @pytest.mark.parametrize("already_relative", [False, True])
    def test_register_uep_definition_stores_a_project_relative_output_directory(
        self, tmp_path: Path, already_relative: bool
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        base = Path() if already_relative else doc.project_root

        definition = service.register_uep_definition(
            doc,
            input_structure_id=host.id,
            parameters={"rows": [{"label": "a"}, {"label": "b"}]},
            output_directory=base / "files" / "uep_out",
        )

        assert definition.calc_type == "castep_uep_source"
        relative = "files/uep_out"
        assert definition.parameters["output_directory"] == relative
        assert doc.provenance[-1].action == "configure_uep"

        service.save_project(doc)
        moved = doc.project_root.rename(tmp_path / "moved.mufinder")
        reopened = service.load_project(moved)
        saved = reopened.calculations[definition.id]
        assert saved.parameters["output_directory"] == relative
        assert reopened.provenance[-1].parameters["output_directory"] == relative
        assert definition_output_directory(reopened, saved) == moved / relative

    @pytest.mark.parametrize("kind", ["windows", "literal", "relative-literal", "legacy-literal"])
    def test_output_survives_relocation_without_rewriting_legacy_data(
        self, tmp_path: Path, kind: str
    ) -> None:
        if kind != "windows" and os.name == "nt":
            pytest.skip("Literal backslashes in POSIX filenames")
        service, doc, host = _document_with_host(tmp_path)
        raw = r"files\uep_out"
        relative = "files/uep_out" if kind == "windows" else raw
        output = doc.project_root / relative
        output.mkdir(parents=True)
        if kind == "relative-literal":
            output = Path(relative)
        definition = service.register_uep_definition(
            doc, input_structure_id=host.id, parameters={}, output_directory=output
        )
        if kind in {"windows", "legacy-literal"}:
            definition.parameters["output_directory"] = raw
        else:
            (doc.project_root / "files/uep_out").mkdir(parents=True)
            raw = "./" + raw
        service.save_project(doc)
        moved = doc.project_root.rename(tmp_path / "moved.mufinder")
        reopened = service.load_project(moved)
        saved = reopened.calculations[definition.id]
        assert definition_output_directory(reopened, saved) == moved / relative
        service.save_project(reopened)
        again = service.load_project(moved)
        assert again.calculations[definition.id].parameters["output_directory"] == raw
        assert (
            definition_output_directory(again, again.calculations[definition.id])
            == moved / relative
        )

    def test_register_muon_relaxation_definition_keeps_only_valid_site_ids(
        self, tmp_path: Path
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        site = MuonSite(label="S1", status="staged", source_structure_id=host.id)
        doc.sites[site.id] = site

        definition = service.register_muon_relaxation_definition(
            doc,
            input_structure_id=host.id,
            parameters={"rows": [{"site_id": str(site.id)}, {"site_id": "not-a-uuid"}, {}]},
            output_directory=doc.project_root / "mr_out",
        )

        assert definition.input_site_ids == [site.id]
        assert definition.calc_type == "castep_muon_relaxation"

    def test_register_definitions_persist_their_parameters_and_provenance_unchanged(
        self,
        tmp_path: Path,
    ) -> None:
        """Characterise the stored definition and provenance shape of every workflow."""

        service, doc, host = _document_with_host(tmp_path)
        site = MuonSite(label="S1", status="relaxed", source_structure_id=host.id)
        doc.sites[site.id] = site
        job = make_job("j", service=service, document=doc)
        outside = Path("/tmp/definitely/outside/root")
        placeholders = {str(host.id): "<host>", str(site.id): "<site>", str(job.id): "<job>"}
        snapshots: dict[str, dict] = {}

        definition = service.register_convergence_cutoff_definition(
            doc,
            host_structure_id=host.id,
            parameters={"sweep_values": [300.0, 360.0], "shift": ValueWithUnit(0.5, "eV")},
            output_directory=doc.project_root / "files" / "cutoff",
            job_ids_by_cutoff={"300": str(job.id)},
            simulation_cell_mode="saved_supercell",
            supercell_source_workflow="muon_relaxation",
        )
        snapshots["cutoff"] = _registration_snapshot(doc, definition, placeholders)
        # Filling the definition's job map later must not rewrite the recorded event.
        definition.parameters["job_ids_by_cutoff"]["360"] = "later"
        assert doc.provenance[-1].parameters["job_ids_by_cutoff"] == {"300": str(job.id)}

        definition = service.register_convergence_kpoint_definition(
            doc,
            input_structure_id=host.id,
            parameters={"sweep_values": [[2, 2, 2], [4, 4, 4], [6, 6, 6]]},
            output_directory=outside,
        )
        snapshots["kpoint"] = _registration_snapshot(doc, definition, placeholders)

        definition = service.register_pristine_relaxation_definition(
            doc,
            host_structure_id=host.id,
            parameters={"rows": [{"label": "a"}]},
            output_directory=doc.project_root / "pristine",
            job_ids_by_label={"a": str(job.id)},
        )
        snapshots["pristine"] = _registration_snapshot(doc, definition, placeholders)

        definition = service.register_muon_relaxation_definition(
            doc,
            input_structure_id=host.id,
            parameters={"rows": [{"site_id": str(site.id)}, {"site_id": "bad"}, "x"]},
            output_directory=doc.project_root / "muon",
        )
        snapshots["muon"] = _registration_snapshot(doc, definition, placeholders)

        definition = service.register_uep_definition(
            doc,
            input_structure_id=host.id,
            parameters={"rows": [{"label": "a"}, {"label": "b"}]},
            output_directory=outside,
            job_ids_by_label={"a": str(job.id)},
        )
        snapshots["uep"] = _registration_snapshot(doc, definition, placeholders)

        definition = service.register_quantum_phonon_definition(
            doc,
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
            parameters={
                "phonon_job_ids_by_label": ["not", "a", "mapping"],
                "job_seed_names_by_label": {"S1": "quantum_S1"},
            },
            output_directory=doc.project_root / "quantum",
            job_ids_by_label={"S1": str(job.id)},
        )
        snapshots["quantum"] = _registration_snapshot(doc, definition, placeholders)

        definition = service.register_nudged_elastic_band_definition(
            doc,
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
            parameters={"method": "NEB"},
            output_directory=doc.project_root / "neb",
        )
        snapshots["neb"] = _registration_snapshot(doc, definition, placeholders)

        assert snapshots == _REGISTRATION_SNAPSHOTS
        # Key order is part of the stored shape: compare the serialised text too.
        assert json.dumps(snapshots) == json.dumps(_REGISTRATION_SNAPSHOTS)
        assert len(doc.calculations) == 7
        assert len(doc.provenance) == 7

    def test_set_recommended_cutoff_persists_to_project_manifest(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "recommended_cutoff.mufinder"
        doc = service.create_project(root, "RecommendedCutoff")

        service.set_recommended_cutoff(
            doc,
            550.0,
            method=CONVERGED_DEFAULT_METHOD,
            energy_threshold=0.001,
            force_threshold=0.05,
            cell_id="11111111-1111-1111-1111-111111111111",
        )

        assert doc.project.recommended_cutoff_energy == pytest.approx(550.0)
        assert doc.project.recommended_cutoff_method == CONVERGED_DEFAULT_METHOD
        assert doc.project.recommended_cutoff_energy_threshold == pytest.approx(0.001)
        assert doc.project.recommended_cutoff_force_threshold == pytest.approx(0.05)
        assert doc.project.recommended_cutoff_cell_id == "11111111-1111-1111-1111-111111111111"
        assert doc.provenance[-1].action == "set_recommended_cutoff"
        assert doc.provenance[-1].description == "Set project recommended cutoff to 550 eV"

        service.save_project(doc)
        loaded = service.load_project(root)
        assert loaded.project.recommended_cutoff_energy == pytest.approx(550.0)
        assert loaded.project.recommended_cutoff_method == CONVERGED_DEFAULT_METHOD
        assert loaded.project.recommended_cutoff_energy_threshold == pytest.approx(0.001)
        assert loaded.project.recommended_cutoff_force_threshold == pytest.approx(0.05)
        assert loaded.project.recommended_cutoff_cell_id == "11111111-1111-1111-1111-111111111111"

    def test_set_recommended_kpoint_grid_persists_to_project_manifest(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "recommended_kpoint.mufinder"
        doc = service.create_project(root, "RecommendedKPoint")

        lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]

        service.set_recommended_kpoint_grid(
            doc,
            (4, 4, 3),
            lattice_vectors=lattice,
            method=CONVERGED_DEFAULT_METHOD,
            energy_threshold=0.001,
            force_threshold=0.05,
            cell_id="22222222-2222-2222-2222-222222222222",
        )

        assert doc.project.recommended_kpoint_grid == (4, 4, 3)
        assert doc.project.recommended_kpoint_method == CONVERGED_DEFAULT_METHOD
        assert doc.project.recommended_kpoint_energy_threshold == pytest.approx(0.001)
        assert doc.project.recommended_kpoint_force_threshold == pytest.approx(0.05)
        assert doc.project.recommended_kpoint_cell_id == "22222222-2222-2222-2222-222222222222"
        assert doc.project.recommended_kpoint_lattice == lattice
        assert doc.provenance[-1].action == "set_recommended_kpoint_grid"

        service.save_project(doc)
        loaded = service.load_project(root)
        assert loaded.project.recommended_kpoint_grid == (4, 4, 3)
        assert loaded.project.recommended_kpoint_method == CONVERGED_DEFAULT_METHOD
        assert loaded.project.recommended_kpoint_energy_threshold == pytest.approx(0.001)
        assert loaded.project.recommended_kpoint_force_threshold == pytest.approx(0.05)
        assert loaded.project.recommended_kpoint_cell_id == "22222222-2222-2222-2222-222222222222"
        assert loaded.project.recommended_kpoint_lattice == lattice

    def test_set_recommended_cutoff_records_stress_threshold_and_trims_text(
        self, tmp_path: Path
    ) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        service.set_recommended_cutoff(
            doc, 450.0, method="energy", stress_threshold=0.1, cell_id=" cellA "
        )

        assert doc.project.recommended_cutoff_stress_threshold == 0.1
        assert doc.project.recommended_cutoff_cell_id == "cellA"
        assert doc.project.recommended_cutoff_method == CONVERGED_DEFAULT_METHOD
        assert doc.provenance[-1].description == "Set project recommended cutoff to 450 eV"

        service.set_recommended_cutoff(doc, 500.0, method="   ", cell_id="   ")

        assert doc.project.recommended_cutoff_method is None
        assert doc.project.recommended_cutoff_cell_id is None

    def test_set_recommended_kpoint_grid_ignores_a_malformed_lattice(self, tmp_path: Path) -> None:
        service, doc, _host = _document_with_host(tmp_path)

        service.set_recommended_kpoint_grid(doc, (2, 2, 2), lattice_vectors=[[1.0, 0.0, 0.0]])

        assert doc.project.recommended_kpoint_grid == (2, 2, 2)
        assert doc.project.recommended_kpoint_lattice is None

    def test_load_project_drops_unparseable_recommended_values(self, tmp_path: Path) -> None:
        service, doc, _host = _document_with_host(tmp_path)
        service.save_project(doc)
        manifest_path = doc.project_root / "project.json"
        payload = json.loads(manifest_path.read_text())
        for key in (
            "recommended_cutoff_energy",
            "recommended_cutoff_energy_threshold",
            "recommended_cutoff_force_threshold",
            "recommended_cutoff_stress_threshold",
            "recommended_kpoint_energy_threshold",
            "recommended_kpoint_force_threshold",
            "recommended_kpoint_stress_threshold",
        ):
            payload[key] = "not-a-number"
        for key in (
            "recommended_cutoff_method",
            "recommended_cutoff_cell_id",
            "recommended_kpoint_method",
            "recommended_kpoint_cell_id",
        ):
            payload[key] = "   "
        payload["recommended_kpoint_grid"] = ["x", "y", "z"]
        payload["recommended_kpoint_lattice"] = [[1.0, 0.0, 0.0], "bad", [0.0, 0.0, 1.0]]
        manifest_path.write_text(json.dumps(payload))

        project = service.load_project(doc.project_root).project

        assert project.recommended_cutoff_energy is None
        assert project.recommended_cutoff_energy_threshold is None
        assert project.recommended_cutoff_method is None
        assert project.recommended_cutoff_cell_id is None
        assert project.recommended_kpoint_grid is None
        assert project.recommended_kpoint_lattice is None
        assert project.recommended_kpoint_method is None
        assert project.recommended_kpoint_cell_id is None

    def test_register_pristine_relaxation_definition_persists_configuration(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        root = tmp_path / "pristine_relax_definition.mufinder"
        doc = service.create_project(root, "PristineRelaxDefinition")
        structure = service.import_structure_file(
            doc, Path("tests/golden/si_geom_opt.cell"), make_active=True
        )

        definition = service.register_pristine_relaxation_definition(
            doc,
            input_structure_id=structure.id,
            parameters={
                "name_prefix": "pristine_relax",
                "rows": [
                    {
                        "label": "row_a",
                        "fix_all_cell": True,
                        "supercell_matrix": None,
                        "parameter_values": {"task": "GEOMETRYOPTIMIZATION"},
                        "added_advanced": [],
                    }
                ],
            },
            output_directory=root / "files" / "pristine_relaxation",
        )

        assert definition.id in doc.calculations
        assert doc.calculations[definition.id].workflow_stage == WorkflowStage.PRISTINE_RELAXATION
        assert (
            doc.calculations[definition.id].parameters["configuration"]["rows"][0]["label"]
            == "row_a"
        )
        assert doc.calculations[definition.id].parameters["job_ids_by_label"] == {}
        assert doc.provenance[-1].action == "configure_pristine_relaxation"

        service.save_project(doc)
        loaded = service.load_project(root)
        loaded_definition = loaded.calculations[definition.id]
        assert loaded_definition.parameters["configuration"]["rows"][0]["label"] == "row_a"
        assert loaded_definition.parameters["job_ids_by_label"] == {}

    def test_register_quantum_phonon_definition_persists_configuration(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        root = tmp_path / "quantum_definition.mufinder"
        doc = service.create_project(root, "QuantumDefinition")
        structure = service.import_structure_file(
            doc, Path("tests/golden/si_geom_opt.cell"), make_active=True
        )
        site = MuonSite(label="siteA", status="relaxed", source_structure_id=structure.id)
        doc.sites[site.id] = site

        definition = service.register_quantum_phonon_definition(
            doc,
            input_structure_ids=[structure.id],
            input_site_ids=[site.id],
            parameters={
                "sources": [{"site_id": str(site.id), "label": "siteA"}],
                "phonon_job_ids_by_label": {str(site.id): "ph-job"},
                "job_seed_names_by_label": {str(site.id): "quantum_siteA"},
            },
            output_directory=root / "files" / "quantum_corrections",
        )

        assert definition.id in doc.calculations
        assert doc.calculations[definition.id].workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
        assert doc.calculations[definition.id].input_site_ids == [site.id]
        assert doc.calculations[definition.id].parameters["configuration"]["sources"] == [
            {"site_id": str(site.id), "label": "siteA"}
        ]
        assert doc.calculations[definition.id].parameters["job_ids_by_label"] == {}
        # A new definition binds each row to its phonon job only.
        assert "singlepoint_job_ids_by_label" not in doc.calculations[definition.id].parameters
        assert doc.calculations[definition.id].parameters["phonon_job_ids_by_label"] == {
            str(site.id): "ph-job"
        }
        assert doc.calculations[definition.id].parameters["job_seed_names_by_label"] == {
            str(site.id): "quantum_siteA"
        }
        assert doc.provenance[-1].action == "configure_quantum_corrections"

        service.save_project(doc)
        loaded = service.load_project(root)
        loaded_definition = loaded.calculations[definition.id]
        assert loaded_definition.input_site_ids == [site.id]
        assert loaded_definition.parameters["configuration"]["sources"][0]["label"] == "siteA"
        assert loaded_definition.parameters["phonon_job_ids_by_label"] == {str(site.id): "ph-job"}

    def test_register_nudged_elastic_band_definition_persists_configuration(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        root = tmp_path / "energy_barriers_neb_definition.mufinder"
        doc = service.create_project(root, "EnergyBarriersNebDefinition")
        structure = service.import_structure_file(
            doc, Path("tests/golden/si_geom_opt.cell"), make_active=True
        )
        site = MuonSite(label="siteA", status="relaxed", source_structure_id=structure.id)
        doc.sites[site.id] = site

        definition = service.register_nudged_elastic_band_definition(
            doc,
            input_structure_ids=[structure.id],
            input_site_ids=[site.id],
            parameters={
                "method": "NEB",
                "sources": [{"site_id": str(site.id), "label": "siteA_to_siteB_path1_neb"}],
            },
            output_directory=root / "files" / "energy_barriers_neb",
        )

        assert definition.id in doc.calculations
        assert doc.calculations[definition.id].workflow_stage == WorkflowStage.ENERGY_BARRIERS
        assert doc.calculations[definition.id].calc_type == "castep_nudged_elastic_band_set"
        assert doc.calculations[definition.id].parameters["configuration"]["method"] == "NEB"
        assert doc.calculations[definition.id].parameters["job_ids_by_label"] == {}
        assert doc.provenance[-1].action == "configure_energy_barriers"

        service.save_project(doc)
        loaded = service.load_project(root)
        loaded_definition = loaded.calculations[definition.id]
        assert (
            loaded_definition.parameters["configuration"]["sources"][0]["label"]
            == "siteA_to_siteB_path1_neb"
        )

    @pytest.mark.parametrize(
        "register",
        ["register_quantum_phonon_definition", "register_nudged_elastic_band_definition"],
    )
    def test_multi_input_definitions_validate_structures_and_sites(
        self, tmp_path: Path, register: str
    ) -> None:
        service, doc, host = _document_with_host(tmp_path)
        site = MuonSite(label="S", status="staged", source_structure_id=host.id)
        doc.sites[site.id] = site
        register_definition = getattr(service, register)

        def _register(structure_ids, site_ids):
            return register_definition(
                doc,
                input_structure_ids=structure_ids,
                input_site_ids=site_ids,
                parameters={},
                output_directory=doc.project_root / "out",
            )

        with pytest.raises(ValueError, match="At least one input structure"):
            _register([], [site.id])
        with pytest.raises(ValueError, match="must reference known structures"):
            _register([uuid4()], [site.id])
        with pytest.raises(ValueError, match="must reference known sites"):
            _register([host.id], [uuid4()])

    def test_save_project_serializes_ui_state_with_value_with_unit(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "ui_state_value_with_unit.mufinder"
        doc = service.create_project(root, "UIStateValueWithUnit")

        doc.ui_state["example"] = {"threshold": ValueWithUnit(value=1e-6, unit="eV")}

        service.save_project(doc)
        loaded = service.load_project(root)

        assert loaded.ui_state["example"]["threshold"] == {"unit": "eV", "value": 1e-6}

    def test_a_stored_integrity_warning_does_not_outlive_the_problem(self, tmp_path: Path) -> None:
        """A clean project whose ``state.json`` kept an old warning loads without it."""

        service = ProjectService()
        root = tmp_path / "stale_warning.mufinder"
        service.save_project(service.create_project(root, "StaleWarning"))
        state_path = root / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["_integrity_warnings"] = ["run 1 references missing job 2"]
        state_path.write_text(json.dumps(state), encoding="utf-8")

        loaded = service.load_project(root)

        assert loaded.integrity_warnings == []
        assert "_integrity_warnings" not in loaded.ui_state
        service.save_project(loaded)
        assert "_integrity_warnings" not in json.loads(state_path.read_text(encoding="utf-8"))

    def test_integrity_findings_are_shown_from_the_load_and_never_saved(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        root = tmp_path / "findings.mufinder"
        document = service.create_project(root, "Findings")
        host = Structure(
            label="Host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(document, host)
        service.save_project(document)
        manifest = json.loads((root / "project.json").read_text(encoding="utf-8"))
        manifest["host_structure_id"] = "00000000-0000-0000-0000-000000000001"
        (root / "project.json").write_text(json.dumps(manifest), encoding="utf-8")

        loaded = service.load_project(root)

        assert loaded.integrity_warnings
        assert loaded.integrity_warnings == service.validate_document(loaded)
        assert "_integrity_warnings" not in loaded.ui_state

    def test_load_project_drops_retired_default_cutoff_ui_state_keys(self, tmp_path: Path) -> None:
        """``state.json`` files from older releases still carry ``default_cut_off_*`` keys."""

        service = ProjectService()
        root = tmp_path / "retired_ui_state_keys.mufinder"
        doc = service.create_project(root, "RetiredUiStateKeys")
        doc.ui_state["uep_form"] = {"kept": True}
        service.save_project(doc)

        state_path = root / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state.update(
            {
                "default_cut_off_energy": 550.0,
                "default_cut_off_energy_method": "converged",
                "default_cut_off_energy_threshold": 0.001,
                "default_cut_off_force_threshold": 0.05,
                "default_cut_off_stress_threshold": 0.1,
                "default_kpoint_stress_threshold": 0.1,
            }
        )
        state_path.write_text(json.dumps(state), encoding="utf-8")

        loaded = service.load_project(root)

        assert RETIRED_UI_STATE_KEYS.isdisjoint(loaded.ui_state)
        assert loaded.ui_state["uep_form"] == {"kept": True}

        # The next save rewrites state.json without the keys, even though nothing
        # else in ui_state changed.
        service.save_project(loaded)
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        assert RETIRED_UI_STATE_KEYS.isdisjoint(saved)
        assert saved["uep_form"] == {"kept": True}

    def test_save_project_roundtrips_convergence_overview_snapshots(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "overview_snapshots.mufinder"
        doc = service.create_project(root, "OverviewSnapshots")

        doc.ui_state["convergence_overview_snapshots"] = {
            "cutoff": {
                "host_structure_id": "host-1",
                "simulation_cell_structure_id": "cell-1",
                "default_value": 550.0,
                "method": "asymptotic",
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
                "plot_data": {
                    "cutoffs": [300.0, 400.0, 550.0],
                    "energies": [-10.0, -10.1, -10.15],
                    "forces": [0.30, 0.18, 0.05],
                    "energy_threshold": 0.001,
                    "force_threshold": 0.05,
                },
            },
            "kpoint": {
                "host_structure_id": "host-1",
                "simulation_cell_structure_id": "cell-2",
                "default_value": [2, 2, 2],
                "method": "delta-threshold",
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
                "point_labels": {"8.0": "Grid: 2 x 2 x 2"},
                "plot_data": {
                    "cutoffs": [8.0],
                    "energies": [-10.0],
                    "forces": [0.05],
                    "energy_threshold": 0.001,
                    "force_threshold": 0.05,
                },
            },
        }

        service.save_project(doc)
        loaded = service.load_project(root)

        assert loaded.ui_state["convergence_overview_snapshots"]["cutoff"][
            "default_value"
        ] == pytest.approx(550.0)
        assert loaded.ui_state["convergence_overview_snapshots"]["kpoint"]["default_value"] == [
            2,
            2,
            2,
        ]

    # --- list_promotable_host_structures ---

    def test_promotable_imported_structure_included(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        promotable = service.list_promotable_host_structures(doc)

        assert len(promotable) == 1
        assert promotable[0].structure_id == host.id
        assert promotable[0].kind == "imported"
        assert "Original" in promotable[0].label

    def test_promotable_supercell_excluded(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        supercell = _supercell_structure(host.id)
        doc.structures[supercell.id] = supercell

        promotable = service.list_promotable_host_structures(doc)

        structure_ids = {h.structure_id for h in promotable}
        assert supercell.id not in structure_ids
        assert host.id in structure_ids

    def test_promotable_completed_pristine_relaxation_included(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        relaxed = Structure(
            label="Fe2O3 relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.1, 0, 0], [0, 10.1, 0], [0, 0, 10.1]],
            species=["O", "Si", "O"],
            fractional_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        promotable = service.list_promotable_host_structures(doc)

        structure_ids = {h.structure_id for h in promotable}
        assert relaxed.id in structure_ids
        assert any(h.kind == "relaxed" for h in promotable)

    def test_promotable_failed_relaxation_excluded(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        relaxed = Structure(
            label="Relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed
        run = CalculationRun(status=JobStatus.ENDED)
        result = Result(calculation_run_id=run.id, derived_structure_ids=[relaxed.id])
        doc.runs[run.id] = run
        doc.results[result.id] = result

        promotable = service.list_promotable_host_structures(doc)

        structure_ids = {h.structure_id for h in promotable}
        assert relaxed.id not in structure_ids

    def test_promotable_non_converged_relaxation_excluded(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        relaxed = Structure(
            label="Relaxed NC",
            origin="pristine_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id, convergence_achieved=False)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        promotable = service.list_promotable_host_structures(doc)

        structure_ids = {h.structure_id for h in promotable}
        assert relaxed.id not in structure_ids

    def test_promotable_muon_relaxation_origin_excluded(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        muoniated = Structure(
            label="Muoniated",
            origin="muon_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O", "H"],
            fractional_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
        )
        doc.structures[muoniated.id] = muoniated
        run, result = _completed_result(muoniated.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        promotable = service.list_promotable_host_structures(doc)

        structure_ids = {h.structure_id for h in promotable}
        assert muoniated.id not in structure_ids

    def test_promotable_order_imported_then_relaxed(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        relaxed = Structure(
            label="Relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        promotable = service.list_promotable_host_structures(doc)

        assert len(promotable) == 2
        assert promotable[0].kind == "imported"
        assert promotable[1].kind == "relaxed"

    def test_promotable_label_includes_job_label(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        job = Job(
            label="Fe2O3 pristine #1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        doc.jobs[job.id] = job
        relaxed = Structure(
            label="Relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
            properties={"source_job_id": str(job.id)},
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        promotable = service.list_promotable_host_structures(doc)

        relaxed_entry = next(h for h in promotable if h.kind == "relaxed")
        assert "Fe2O3 pristine #1" in relaxed_entry.label

    def test_a_relaxed_host_is_named_by_its_relaxation_row(self, tmp_path: Path) -> None:
        """The entry reads ``relax_1`` as the Pristine Relaxation page does, not the job label."""

        service, doc = _make_doc(tmp_path)
        service.add_structure(doc, silicon_oxide_host())
        _relaxed_host_of_row(service, doc, "relax_1")

        relaxed_entry = next(
            h for h in service.list_promotable_host_structures(doc) if h.kind == "relaxed"
        )

        assert relaxed_entry.label == "Relaxed — relax_1 (2026-11-26)"
        assert "pristine_relax_" not in relaxed_entry.provenance_hint

    def test_relaxed_hosts_whose_rows_share_a_label_keep_their_job_labels(
        self, tmp_path: Path
    ) -> None:
        """Two definitions each with a ``relax_1`` row: the entries must still read apart."""

        service, doc = _make_doc(tmp_path)
        service.add_structure(doc, silicon_oxide_host())
        pbe = _relaxed_host_of_row(service, doc, "relax_1", prefix="pbe_relax")
        pbesol = _relaxed_host_of_row(service, doc, "relax_1", prefix="pbesol_relax")
        only = _relaxed_host_of_row(service, doc, "relax_2", prefix="pbe_relax")

        labels = {h.structure_id: h.label for h in service.list_promotable_host_structures(doc)}

        assert labels[pbe.id] == "Relaxed — pbe_relax_relax_1 (2026-11-26)"
        assert labels[pbesol.id] == "Relaxed — pbesol_relax_relax_1 (2026-11-26)"
        assert labels[only.id] == "Relaxed — relax_2 (2026-11-26)"
        assert service.host_structure_source(doc, pbe) == "Pristine relaxation pbe_relax_relax_1"

    def test_a_fallback_job_label_that_matches_another_row_is_resolved_too(
        self, tmp_path: Path
    ) -> None:
        """Two ``relax_1`` rows fall back to job labels; a third row already named like one of them."""

        service, doc = _make_doc(tmp_path)
        service.add_structure(doc, silicon_oxide_host())
        first = _relaxed_host_of_row(service, doc, "relax_1", prefix="pbe")
        second = _relaxed_host_of_row(service, doc, "relax_1", prefix="lda")
        third = _relaxed_host_of_row(service, doc, "pbe_relax_1", prefix="other")

        labels = [
            h.label for h in service.list_promotable_host_structures(doc) if h.kind == "relaxed"
        ]

        assert len(set(labels)) == 3
        assert {first.id, second.id, third.id} <= {
            h.structure_id for h in service.list_promotable_host_structures(doc)
        }

    def test_an_unfinished_relaxation_does_not_take_a_listed_hosts_row_name(
        self, tmp_path: Path
    ) -> None:
        service, doc = _make_doc(tmp_path)
        service.add_structure(doc, silicon_oxide_host())
        listed = _relaxed_host_of_row(service, doc, "relax_1", prefix="pbe")
        unfinished = _relaxed_host_of_row(service, doc, "relax_1", prefix="lda")
        for result in list(doc.results.values()):
            if unfinished.id in result.derived_structure_ids:
                doc.runs[result.calculation_run_id].status = JobStatus.ENDED

        labels = {h.structure_id: h.label for h in service.list_promotable_host_structures(doc)}

        assert labels[listed.id] == "Relaxed — relax_1 (2026-11-26)"
        assert unfinished.id not in labels
        assert service.host_structure_source(doc, listed) == "Pristine relaxation relax_1"

    def test_stage_row_labels_names_each_job_as_job_row_label_does(self, tmp_path: Path) -> None:
        from mufinder.services.project_document import job_row_label, stage_row_labels

        service, doc = _make_doc(tmp_path)
        service.add_structure(doc, silicon_oxide_host())
        _relaxed_host_of_row(service, doc, "relax_1", prefix="pbe")
        _relaxed_host_of_row(service, doc, "relax_2", prefix="pbe")

        labels = stage_row_labels(doc, WorkflowStage.PRISTINE_RELAXATION)

        assert sorted(labels.values()) == ["relax_1", "relax_2"]
        for job in doc.jobs.values():
            assert labels[str(job.id)] == job_row_label(doc, job)
        assert stage_row_labels(doc, WorkflowStage.CONVERGENCE_CUTOFF) == {}

    def test_a_pristine_row_label_is_taken_as_typed(self, tmp_path: Path) -> None:
        """``muonium:trial`` is a Pristine Relaxation row's own name, not a charge-state key."""
        service, doc = _make_doc(tmp_path)
        service.add_structure(doc, silicon_oxide_host())
        relaxed = _relaxed_host_of_row(service, doc, "muonium:trial")

        promotable = service.list_promotable_host_structures(doc)
        entry = next(h for h in promotable if h.kind == "relaxed")

        assert entry.label == "Relaxed — muonium:trial (2026-11-26)"
        assert entry.name == "muonium:trial"
        assert (
            service.host_structure_source(doc, relaxed, promotable)
            == "Pristine relaxation muonium:trial"
        )
        assert service.host_structure_source(doc, relaxed) == "Pristine relaxation muonium:trial"

    def test_host_structure_source_names_the_file_the_relaxation_row_or_the_label(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        imported = silicon_oxide_host(source_file="imports/SiO2.cif")
        service.add_structure(doc, imported)
        relaxed = _relaxed_host_of_row(service, doc, "relax_1")
        orphan = Structure(
            label="Relaxed elsewhere",
            origin="pristine_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
            properties={"source_job_id": "not-a-uuid"},
        )

        assert service.host_structure_source(doc, imported) == "imports/SiO2.cif"
        assert service.host_structure_source(doc, relaxed) == "Pristine relaxation relax_1"
        assert service.host_structure_source(doc, orphan) == "Relaxed elsewhere"
        assert service.host_structure_source(doc, None) is None

    def test_promotable_keeps_current_active_promoted_host_after_relaxation_removed(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        original = silicon_oxide_host()
        service.add_structure(doc, original)
        relaxed = _relaxed_host_of_row(service, doc, "relax_1")
        service.set_active_host_structure(doc, relaxed.id)

        # Removing the relaxation's run/result leaves relaxed as the active host;
        # promotable_host_structures keeps it selectable until the user switches away.
        doc.runs.clear()
        doc.results.clear()
        promotable = service.list_promotable_host_structures(doc)
        assert relaxed.id in {entry.structure_id for entry in promotable}

        # Switching back to the original host drops the removed relaxation from promotable choices.
        service.set_active_host_structure(doc, original.id)
        promotable_after = service.list_promotable_host_structures(doc)
        assert relaxed.id not in {entry.structure_id for entry in promotable_after}

    # --- set_active_host_structure ---

    def test_set_active_host_switches_structure(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        original = silicon_oxide_host()
        service.add_structure(doc, original)
        relaxed = Structure(
            label="Relaxed host",
            origin="pristine_relaxation",
            lattice_vectors=[[11.0, 0, 0], [0, 11.0, 0], [0, 0, 11.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        service.set_active_host_structure(doc, relaxed.id)

        assert doc.project.host_structure_id == relaxed.id

    def test_set_active_host_no_op_when_already_active(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        initial_provenance_count = len(doc.provenance)

        service.set_active_host_structure(doc, host.id)

        assert doc.project.host_structure_id == host.id
        assert len(doc.provenance) == initial_provenance_count  # no new provenance record

    def test_set_active_host_rejects_non_promotable(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        supercell = _supercell_structure(host.id)
        doc.structures[supercell.id] = supercell

        with pytest.raises(ValueError, match="not eligible"):
            service.set_active_host_structure(doc, supercell.id)

    def test_set_active_host_appends_provenance(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        original = silicon_oxide_host()
        service.add_structure(doc, original)
        relaxed = Structure(
            label="Relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[11.0, 0, 0], [0, 11.0, 0], [0, 0, 11.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result
        before = len(doc.provenance)

        service.set_active_host_structure(doc, relaxed.id)

        assert len(doc.provenance) == before + 1
        record = doc.provenance[-1]
        assert record.action == "set_active_host_structure"
        assert str(relaxed.id) in record.parameters.get("new_host_structure_id", "")
        assert record.parameters["new_host_structure_label"] == "Relaxed"
        assert record.parameters["previous_host_structure_label"] == original.label

    def test_set_active_host_rebinds_magnetic_structure(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        original = Structure(
            label="Magnetic host",
            origin="imported",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["Fe"],
            fractional_positions=[[0, 0, 0]],
            properties={"magnetic_structure": {"moments": [{"vector": [0, 0, 2.0]}]}},
        )
        service.add_structure(doc, original)
        doc.project.magnetic_structure = original.properties["magnetic_structure"]

        relaxed = Structure(
            label="Relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.1, 0, 0], [0, 10.1, 0], [0, 0, 10.1]],
            species=["Fe"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        service.set_active_host_structure(doc, relaxed.id)

        assert doc.project.magnetic_structure is None

    def test_set_active_host_preserves_magnetic_if_new_host_has_it(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        original = silicon_oxide_host()
        service.add_structure(doc, original)
        magnetic_data = {"moments": [{"vector": [0, 0, 2.0]}]}
        relaxed = Structure(
            label="Magnetic relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.1, 0, 0], [0, 10.1, 0], [0, 0, 10.1]],
            species=["Fe"],
            fractional_positions=[[0, 0, 0]],
            properties={"magnetic_structure": magnetic_data},
        )
        doc.structures[relaxed.id] = relaxed
        run, result = _completed_result(relaxed.id)
        doc.runs[run.id] = run
        doc.results[result.id] = result

        service.set_active_host_structure(doc, relaxed.id)

        assert doc.project.magnetic_structure == magnetic_data

    # --- resolve_underlying_host ---

    def test_resolve_host_for_imported_structure(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        assert service.resolve_underlying_host(doc, host.id) == host.id

    def test_resolve_host_for_pristine_relaxation(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        relaxed = Structure(
            label="Relaxed",
            origin="pristine_relaxation",
            lattice_vectors=[[10.1, 0, 0], [0, 10.1, 0], [0, 0, 10.1]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[relaxed.id] = relaxed

        assert service.resolve_underlying_host(doc, relaxed.id) == relaxed.id

    def test_resolve_host_through_supercell(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        supercell = _supercell_structure(host.id)
        doc.structures[supercell.id] = supercell

        assert service.resolve_underlying_host(doc, supercell.id) == host.id

    def test_resolve_host_through_muon_relaxation_output(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        supercell = _supercell_structure(host.id)
        doc.structures[supercell.id] = supercell
        muoniated = Structure(
            label="Muoniated",
            origin="muon_relaxation",
            lattice_vectors=[[20.0, 0, 0], [0, 20.0, 0], [0, 0, 20.0]],
            species=["O", "H"],
            fractional_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
            parent_structure_id=supercell.id,
        )
        doc.structures[muoniated.id] = muoniated

        assert service.resolve_underlying_host(doc, muoniated.id) == host.id

    def test_resolve_host_broken_chain_returns_none(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        orphan_parent_id = uuid4()
        muoniated = Structure(
            label="Orphan",
            origin="muon_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
            parent_structure_id=orphan_parent_id,
        )
        doc.structures[muoniated.id] = muoniated

        assert service.resolve_underlying_host(doc, muoniated.id) is None

    def test_resolve_host_cycle_returns_none(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        a = Structure(
            label="A",
            origin="muon_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        b = Structure(
            label="B",
            origin="muon_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        a.parent_structure_id = b.id
        b.parent_structure_id = a.id
        doc.structures[a.id] = a
        doc.structures[b.id] = b

        assert service.resolve_underlying_host(doc, a.id) is None

    def test_resolve_host_unknown_structure_returns_none(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)

        assert service.resolve_underlying_host(doc, uuid4()) is None

    # --- validate_sites_match_active_host ---

    def test_validate_sites_no_mismatch(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        site = MuonSite(label="S1", status="generated", source_structure_id=host.id)
        doc.sites[site.id] = site

        assert service.validate_sites_match_active_host(doc, [site.id]) is None

    def test_validate_sites_mismatch_detected(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        other_host = Structure(
            label="Other",
            origin="imported",
            lattice_vectors=[[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]],
            species=["C"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[other_host.id] = other_host
        site = MuonSite(label="S1", status="generated", source_structure_id=other_host.id)
        doc.sites[site.id] = site

        mismatch = service.validate_sites_match_active_host(doc, [site.id])

        assert isinstance(mismatch, SiteHostMismatch)
        assert mismatch.active_host_id == host.id
        assert len(mismatch.offenders) == 1
        offender_site_id, _, offender_source_id, _ = mismatch.offenders[0]
        assert offender_site_id == site.id
        assert offender_source_id == other_host.id

    def test_validate_sites_skips_unknown_site_ids(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)

        assert service.validate_sites_match_active_host(doc, [uuid4()]) is None

    def test_validate_sites_no_active_host_returns_none(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        site = MuonSite(label="S1", status="generated", source_structure_id=uuid4())
        doc.sites[site.id] = site

        assert service.validate_sites_match_active_host(doc, [site.id]) is None

    # --- validate_structures_match_active_host ---

    def test_validate_structures_no_mismatch(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        supercell = _supercell_structure(host.id)
        doc.structures[supercell.id] = supercell
        muoniated = Structure(
            label="Muoniated",
            origin="muon_relaxation",
            lattice_vectors=[[20.0, 0, 0], [0, 20.0, 0], [0, 0, 20.0]],
            species=["O", "H"],
            fractional_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
            parent_structure_id=supercell.id,
        )
        doc.structures[muoniated.id] = muoniated

        assert service.validate_structures_match_active_host(doc, [muoniated.id]) is None

    def test_validate_structures_mismatch_detected(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host_a = silicon_oxide_host()
        service.add_structure(doc, host_a)
        host_b = Structure(
            label="Host B",
            origin="imported",
            lattice_vectors=[[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]],
            species=["C"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[host_b.id] = host_b
        supercell_b = _supercell_structure(host_b.id)
        doc.structures[supercell_b.id] = supercell_b
        muoniated_b = Structure(
            label="Muoniated B",
            origin="muon_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["C", "H"],
            fractional_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
            parent_structure_id=supercell_b.id,
        )
        doc.structures[muoniated_b.id] = muoniated_b

        mismatch = service.validate_structures_match_active_host(doc, [muoniated_b.id])

        assert isinstance(mismatch, StructureHostMismatch)
        assert mismatch.active_host_id == host_a.id
        assert len(mismatch.offenders) == 1
        offender_struct_id, _, resolved_host_id, _ = mismatch.offenders[0]
        assert offender_struct_id == muoniated_b.id
        assert resolved_host_id == host_b.id

    def test_validate_structures_no_active_host_returns_none(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)

        assert service.validate_structures_match_active_host(doc, [uuid4()]) is None

    def test_recommended_xc_functional_follows_adopted_convergence_and_persists(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        root = tmp_path / "recommended_xc.mufinder"
        doc = service.create_project(root, "RecommendedXC")
        assert doc.project.recommended_xc_functional is None

        # Adopting a convergence result makes its functional the project default.
        service.set_recommended_cutoff(doc, 550.0, xc_functional="pbe")
        assert doc.project.recommended_cutoff_xc_functional == "PBE"
        assert doc.project.recommended_xc_functional == "PBE"
        assert doc.provenance[-1].parameters["recommended_cutoff_xc_functional"] == "PBE"

        # A sweep with no single functional records nothing and leaves the default alone.
        service.set_recommended_kpoint_grid(doc, (4, 4, 4), xc_functional=None)
        assert doc.project.recommended_kpoint_xc_functional is None
        assert doc.project.recommended_xc_functional == "PBE"

        service.set_recommended_kpoint_grid(doc, (4, 4, 4), xc_functional="LDA")
        assert doc.project.recommended_kpoint_xc_functional == "LDA"
        assert doc.project.recommended_xc_functional == "LDA"

        # Editing the default directly keeps what each value was converged with.
        service.set_recommended_xc_functional(doc, " pbesol ")
        assert doc.project.recommended_xc_functional == "PBESOL"
        assert doc.project.recommended_cutoff_xc_functional == "PBE"
        assert doc.project.recommended_kpoint_xc_functional == "LDA"
        assert doc.provenance[-1].action == "set_recommended_xc_functional"
        assert doc.provenance[-1].parameters == {"recommended_xc_functional": "PBESOL"}

        service.save_project(doc)
        loaded = service.load_project(root)
        assert loaded.project.recommended_xc_functional == "PBESOL"
        assert loaded.project.recommended_cutoff_xc_functional == "PBE"
        assert loaded.project.recommended_kpoint_xc_functional == "LDA"

        service.set_recommended_xc_functional(doc, None)
        assert doc.project.recommended_xc_functional is None
        assert "Cleared" in doc.provenance[-1].description

    def test_clear_recommended_defaults_removes_value_and_metadata(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "clear_defaults.mufinder"
        doc = service.create_project(root, "ClearDefaults")
        service.set_recommended_cutoff(
            doc,
            550.0,
            method="asymptotic",
            energy_threshold=0.001,
            cell_id="c",
            xc_functional="PBE",
        )
        service.set_recommended_kpoint_grid(
            doc,
            (4, 4, 4),
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            method="delta-threshold",
            xc_functional="PBE",
        )

        service.clear_recommended_cutoff(doc)
        assert doc.provenance[-1].action == "clear_recommended_cutoff"
        service.clear_recommended_kpoint_grid(doc)
        assert doc.provenance[-1].action == "clear_recommended_kpoint_grid"

        project = doc.project
        assert project.recommended_cutoff_energy is None
        assert project.recommended_cutoff_method is None
        assert project.recommended_cutoff_energy_threshold is None
        assert project.recommended_cutoff_cell_id is None
        assert project.recommended_cutoff_xc_functional is None
        assert project.recommended_kpoint_grid is None
        assert project.recommended_kpoint_lattice is None
        assert project.recommended_kpoint_method is None
        assert project.recommended_kpoint_xc_functional is None
        # The functional is its own default and survives.
        assert project.recommended_xc_functional == "PBE"

        service.save_project(doc)
        loaded = service.load_project(root)
        assert loaded.project.recommended_cutoff_energy is None
        assert loaded.project.recommended_kpoint_grid is None

    def test_failure_reason_is_recorded_cleared_and_persisted(self, tmp_path: Path) -> None:
        service = ProjectService()
        root = tmp_path / "failure_reason.mufinder"
        doc = service.create_project(root, "EndReason")
        job = service.add_job(
            doc,
            label="Timeout",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
        )
        service.submit_job(job)
        service.mark_job_active(job, JobActivity.RUNNING)
        service.end_job(job, EndReason.WALLTIME, "walltime")
        service.record_job_terminal_event(
            doc, action="job_stopped", job=job, error_message="walltime"
        )

        assert doc.provenance[-1].parameters["failure_reason"] == "walltime"
        service.save_project(doc)
        assert service.load_project(root).jobs[job.id].end_reason == EndReason.WALLTIME

        service.submit_job(job)
        assert job.end_reason is None
        service.mark_job_active(job, JobActivity.RUNNING)
        service.end_job(job, EndReason.OUT_OF_MEMORY, "oom")
        service.reset_failed_job(job)
        assert job.end_reason is None


def _definition_at(
    document, stage: WorkflowStage, *, calc_type: str = "", day: int = 1
) -> CalculationDefinition:
    definition = CalculationDefinition(
        workflow_stage=stage,
        calc_type=calc_type,
        created_at=datetime(2025, 1, day, tzinfo=UTC),
    )
    document.calculations[definition.id] = definition
    return definition


def _magnetic_host_document(tmp_path: Path):
    service = ProjectService()
    document = service.create_project(tmp_path / "magnetic.mufinder", "Magnetic")
    host = magnetic_silicon_oxide_host()
    service.add_structure(document, host)
    return service, document, host


def _built_model_payload() -> dict:
    """A Magnetic Fields builder payload: one z wave on every atom at ``k = (0, 0, 1/2)``."""

    return to_jsonable(collinear_waves_model((0.0, 0.0, 0.5)).to_json())


_DOUBLE = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def _host_with_other(service, doc) -> tuple[Structure, Structure]:
    host = silicon_oxide_host()
    other = silicon_oxide_host()
    service.add_structure(doc, host)
    service.add_structure(doc, other)
    doc.project.host_structure_id = host.id
    return host, other


class TestProjectServiceQueriesMagnetismAndJobPersistence:
    def test_definitions_for_stage_lists_matching_definitions_newest_first(
        self, tmp_path: Path
    ) -> None:
        doc = ProjectService().create_project(tmp_path / "defs.mufinder", "Defs")
        older = _definition_at(doc, WorkflowStage.UEP, day=1)
        newer = _definition_at(doc, WorkflowStage.UEP, day=3)
        _definition_at(doc, WorkflowStage.PRISTINE_RELAXATION, day=5)

        assert definitions_for_stage(doc, WorkflowStage.UEP) == [newer, older]
        assert definitions_for_stage(doc, WorkflowStage.CONVERGENCE_CUTOFF) == []

    def test_definitions_for_stage_filters_on_calc_type(self, tmp_path: Path) -> None:
        doc = ProjectService().create_project(tmp_path / "defs.mufinder", "Defs")
        wanted = _definition_at(doc, WorkflowStage.ENERGY_BARRIERS, calc_type="neb_set", day=1)
        _definition_at(doc, WorkflowStage.ENERGY_BARRIERS, calc_type="ts_set", day=2)

        assert definitions_for_stage(doc, WorkflowStage.ENERGY_BARRIERS, calc_type="neb_set") == [
            wanted
        ]
        assert len(definitions_for_stage(doc, WorkflowStage.ENERGY_BARRIERS)) == 2

    def test_active_definition_prefers_the_ui_state_selection(self, tmp_path: Path) -> None:
        doc = ProjectService().create_project(tmp_path / "active.mufinder", "Active")
        older = _definition_at(doc, WorkflowStage.UEP, day=1)
        _definition_at(doc, WorkflowStage.UEP, day=2)
        doc.ui_state["active_uep"] = str(older.id)

        assert active_definition(doc, WorkflowStage.UEP, active_key="active_uep") is older

    @pytest.mark.parametrize(
        "selection",
        ["not-a-uuid", "00000000-0000-4000-8000-000000000000", 7, "other-stage", "other-calc-type"],
    )
    def test_active_definition_falls_back_to_the_newest_match(
        self, tmp_path: Path, selection: object
    ) -> None:
        doc = ProjectService().create_project(tmp_path / "active.mufinder", "Active")
        _definition_at(doc, WorkflowStage.MUON_RELAXATION, calc_type="muon_set", day=1)
        newest = _definition_at(doc, WorkflowStage.MUON_RELAXATION, calc_type="muon_set", day=2)
        other_stage = _definition_at(doc, WorkflowStage.UEP, day=9)
        other_calc_type = _definition_at(
            doc, WorkflowStage.MUON_RELAXATION, calc_type="other", day=9
        )
        doc.ui_state["active_muon"] = {
            "other-stage": str(other_stage.id),
            "other-calc-type": str(other_calc_type.id),
        }.get(selection, selection)

        resolved = active_definition(
            doc, WorkflowStage.MUON_RELAXATION, calc_type="muon_set", active_key="active_muon"
        )

        assert resolved is newest

    def test_active_definition_without_a_key_or_match(self, tmp_path: Path) -> None:
        doc = ProjectService().create_project(tmp_path / "active.mufinder", "Active")
        first = _definition_at(
            doc, WorkflowStage.QUANTUM_CORRECTIONS, calc_type="phonon_set", day=1
        )
        doc.ui_state["ignored"] = str(uuid4())

        assert (
            active_definition(doc, WorkflowStage.QUANTUM_CORRECTIONS, calc_type="phonon_set")
            is first
        )
        assert active_definition(doc, WorkflowStage.UEP, active_key="ignored") is None

    def test_job_for_mapping_key_resolves_the_mapped_job(self, tmp_path: Path) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "jobs.mufinder", "Jobs")
        job = service.add_job(
            doc, label="a", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
        )
        definition = _definition_at(doc, WorkflowStage.UEP)
        definition.parameters["job_ids_by_label"] = {"a": str(job.id)}
        definition.parameters["job_ids_by_cutoff"] = {"300": str(job.id)}

        assert job_for_mapping_key(doc, definition, "a") is job
        assert job_for_mapping_key(doc, definition, "300", mapping_name="job_ids_by_cutoff") is job
        assert job_for_mapping_key(doc, definition, "a", calc_type="castep_uep_source") is job

    @pytest.mark.parametrize(
        "case",
        [
            "no-definition",
            "no-mapping",
            "not-a-mapping",
            "unmapped",
            "non-string",
            "bad-uuid",
            "missing-job",
            "calc-type",
        ],
    )
    def test_job_for_mapping_key_returns_none_when_unresolvable(
        self, tmp_path: Path, case: str
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "jobs.mufinder", "Jobs")
        job = service.add_job(
            doc, label="a", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
        )
        definition = _definition_at(doc, WorkflowStage.UEP)
        mapping: object = {
            "no-mapping": None,
            "not-a-mapping": [str(job.id)],
            "unmapped": {"b": str(job.id)},
            "non-string": {"a": 42},
            "bad-uuid": {"a": "not-a-uuid"},
            "missing-job": {"a": str(uuid4())},
        }.get(case, {"a": str(job.id)})
        if mapping is not None:
            definition.parameters["job_ids_by_label"] = mapping

        resolved = job_for_mapping_key(
            doc,
            None if case == "no-definition" else definition,
            "a",
            calc_type="castep_other" if case == "calc-type" else None,
        )

        assert resolved is None

    def test_a_held_configured_record_goes_to_the_holder_not_the_journal(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "held.mufinder", "Held")
        host = Structure(
            label="Host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(document, host)
        held: list = []

        definition = service.register_pristine_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters={"name_prefix": "p", "rows": [{"label": "a"}]},
            output_directory=document.project_root / "files" / "pristine_relaxation",
            hold_record=held.append,
        )

        assert definition.id in document.calculations
        assert [record.action for record in held] == ["configure_pristine_relaxation"]
        assert held[0].output_entity_ids == [definition.id]
        assert document.provenance == []
        assert not (document.project_root / "provenance.jsonl").exists()

    def test_a_relaxation_definitions_configured_record_is_rebuilt_as_registration_wrote_it(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "rebuilt.mufinder", "Rebuilt")
        host = Structure(
            label="Host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(document, host)
        held: list = []
        site_id = "6f1d8c1e-2f5a-4a3e-9a51-2c4b7d1e0a11"
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters={"rows": [{"label": "Site 1", "site_id": site_id}]},
            output_directory=document.project_root / "files" / "muon_relaxation",
            hold_record=held.append,
        )

        rebuilt = service.row_configure_record(definition)

        (original,) = held
        assert document.provenance == []
        assert (rebuilt.action, rebuilt.description) == (original.action, original.description)
        assert rebuilt.parameters == original.parameters
        assert rebuilt.input_entity_ids == original.input_entity_ids
        empty = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters={"rows": []},
            output_directory=document.project_root / "files" / "muon_relaxation",
        )
        assert service.row_configure_record(empty) is None

    @pytest.mark.parametrize(
        ("register", "description"),
        [
            ("register_hyperfine_definition", "Configured Hyperfine Coupling with 1 relaxed site"),
            (
                "register_quantum_phonon_definition",
                "Configured Quantum Corrections with 1 relaxed site",
            ),
        ],
    )
    def test_a_relaxed_site_definitions_configured_record_is_rebuilt_as_registration_wrote_it(
        self, tmp_path: Path, register: str, description: str
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "rebuilt.mufinder", "Rebuilt")
        site = add_relaxed_muon_site(document, label="siteA")
        held: list = []
        definition = getattr(service, register)(
            document,
            input_structure_ids=[next(iter(document.structures))],
            input_site_ids=[site.id],
            parameters={"sources": [{"key": str(site.id)}], "selected_sources": [str(site.id)]},
            output_directory=document.project_root / "files" / "relaxed_sites",
            hold_record=held.append,
        )

        rebuilt = service.row_configure_record(definition, document)

        (original,) = held
        assert document.provenance == []
        assert (rebuilt.action, rebuilt.description) == (original.action, description)
        assert rebuilt.description == original.description
        assert rebuilt.parameters == original.parameters
        assert rebuilt.input_entity_ids == original.input_entity_ids
        # The source is named as the page shows its site, not by its key.
        assert original.parameters["shown_source_names"] == {str(site.id): "siteA"}

    @pytest.mark.parametrize(
        ("register", "page"),
        [
            ("register_hyperfine_definition", "Hyperfine Coupling"),
            ("register_quantum_phonon_definition", "Quantum Corrections"),
        ],
    )
    def test_a_relaxed_site_definitions_record_counts_a_site_once_per_charge_state(
        self, tmp_path: Path, register: str, page: str
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "charges.mufinder", "Charges")
        site = add_relaxed_muon_site(document, label="siteA")
        keys = [str(site.id), f"{site.id}:muonium"]
        held: list = []
        definition = getattr(service, register)(
            document,
            input_structure_ids=[next(iter(document.structures))],
            # One site relaxed in two charge states is two rows, as the Journal card counts them.
            input_site_ids=[site.id],
            parameters={"sources": [{"key": key} for key in keys], "selected_sources": keys},
            output_directory=document.project_root / "files" / "relaxed_sites",
            hold_record=held.append,
        )

        expected = f"Configured {page} with 2 relaxed sites"
        assert held[0].description == expected
        assert service.row_configure_record(definition).description == expected

    def test_set_host_magnetic_configuration_stores_spins_and_propagation(
        self, tmp_path: Path
    ) -> None:
        service, document, host = _magnetic_host_document(tmp_path)

        assert service.set_host_magnetic_configuration(document, [2.0, -2.25], [0.125, 0.0, 0.25])

        expected = {
            "propagation_vector": [0.125, 0.0, 0.25],
            "moments": [
                {
                    "label": "Si1",
                    "atom_index": 0,
                    "vector": [0.0, 0.0, 2.0],
                    "coordinate_system": "cartesian",
                },
                {
                    "label": "O2",
                    "atom_index": 1,
                    "vector": [0.0, 0.0, -2.25],
                    "coordinate_system": "cartesian",
                },
            ],
        }
        assert host.properties["atomic_spins"] == [2.0, -2.25]
        assert host.properties["propagation_vector"] == [0.125, 0.0, 0.25]
        assert host.properties["magnetic_structure"] == expected
        assert document.project.magnetic_structure is host.properties["magnetic_structure"]

        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        assert reloaded.structures[host.id].properties["magnetic_structure"] == expected
        assert reloaded.project.magnetic_structure == expected

    def test_set_host_magnetic_configuration_with_spins_only(self, tmp_path: Path) -> None:
        service, document, host = _magnetic_host_document(tmp_path)

        service.set_host_magnetic_configuration(document, [0.0, 1.5], [0.0, 0.0, 0.0])

        expected = {
            "propagation_vector": [0.0, 0.0, 0.0],
            "moments": [
                {
                    "label": "O2",
                    "atom_index": 1,
                    "vector": [0.0, 0.0, 1.5],
                    "coordinate_system": "cartesian",
                },
            ],
        }
        assert host.properties["atomic_spins"] == [0.0, 1.5]
        assert host.properties["propagation_vector"] == [0.0, 0.0, 0.0]
        assert host.properties["magnetic_structure"] == expected
        assert document.project.magnetic_structure == expected
        (component,) = magnetic_model_for_host(document.project.magnetic_structure, host).components
        assert component.selector.values == (1,)

    def test_a_saved_moment_without_an_atom_index_is_read_by_its_label(
        self, tmp_path: Path
    ) -> None:
        service, document, host = _magnetic_host_document(tmp_path)
        service.set_host_magnetic_configuration(document, [0.0, 1.5], [0.0, 0.0, 0.0])
        del host.properties["magnetic_structure"]["moments"][0]["atom_index"]
        service.save_project(document)

        reloaded = service.load_project(document.project_root)

        reloaded_host = reloaded.structures[host.id]
        assert "atom_index" not in reloaded_host.properties["magnetic_structure"]["moments"][0]
        (component,) = magnetic_model_for_host(
            reloaded.project.magnetic_structure, reloaded_host
        ).components
        assert component.label == "O2"
        assert component.selector.values == (1,)

    def test_set_host_magnetic_configuration_with_propagation_only(self, tmp_path: Path) -> None:
        service, document, host = _magnetic_host_document(tmp_path)

        service.set_host_magnetic_configuration(document, [0.0, 0.0], [0.5, 0.0, 0.0])

        expected = {"propagation_vector": [0.5, 0.0, 0.0], "moments": []}
        assert host.properties["atomic_spins"] == [0.0, 0.0]
        assert host.properties["propagation_vector"] == [0.5, 0.0, 0.0]
        assert host.properties["magnetic_structure"] == expected
        assert document.project.magnetic_structure == expected

    def test_set_host_magnetic_configuration_all_zero_clears_the_structure(
        self, tmp_path: Path
    ) -> None:
        service, document, host = _magnetic_host_document(tmp_path)
        service.set_host_magnetic_configuration(document, [1.0, -1.5], [0.0, 0.0, 0.25])

        service.set_host_magnetic_configuration(document, [0.0, 0.0], [0.0, 0.0, 0.0])

        assert host.properties["atomic_spins"] == [0.0, 0.0]
        assert host.properties["propagation_vector"] == [0.0, 0.0, 0.0]
        assert "magnetic_structure" not in host.properties
        assert document.project.magnetic_structure is None

    def test_set_host_magnetic_configuration_rejects_a_wrong_length_propagation_vector(
        self,
        tmp_path: Path,
    ) -> None:
        service, document, host = _magnetic_host_document(tmp_path)
        service.set_host_magnetic_configuration(document, [1.0, -1.5], [0.0, 0.0, 0.25])
        stored = copy.deepcopy(host.properties)

        with pytest.raises(ValueError, match="three components, not 2"):
            service.set_host_magnetic_configuration(document, [2.0, 0.0], [0.5, 0.5])

        assert host.properties == stored
        assert document.project.magnetic_structure == stored["magnetic_structure"]

    def test_set_host_magnetic_configuration_without_a_host_changes_nothing(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "empty.mufinder", "Empty")

        assert not service.set_host_magnetic_configuration(document, [1.0], [0.0, 0.0, 0.5])
        assert document.project.magnetic_structure is None

    @pytest.mark.parametrize(
        ("spins", "propagation"),
        [
            ([2.0, -0.5], [0.0, 0.0, 0.25]),
            ([0.0, 0.0], [0.5, 0.0, 0.0]),
            ([0.0, 0.0], [0.0, 0.0, 0.0]),
        ],
        ids=["spins", "propagation", "all-zero"],
    )
    def test_set_host_magnetic_configuration_keeps_a_built_model(
        self, tmp_path: Path, spins: list[float], propagation: list[float]
    ) -> None:
        service, document, host = _magnetic_host_document(tmp_path)
        built = _built_model_payload()
        document.project.magnetic_structure = built
        host.properties["magnetic_structure"] = copy.deepcopy(built)

        assert service.set_host_magnetic_configuration(document, spins, propagation)

        assert host.properties["atomic_spins"] == spins
        assert host.properties["propagation_vector"] == propagation
        assert document.project.magnetic_structure == built
        assert host.properties["magnetic_structure"] == built
        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        reloaded_host = reloaded.structures[host.id]
        assert reloaded.project.magnetic_structure == built
        assert reloaded_host.properties["magnetic_structure"] == built
        assert reloaded_host.properties["atomic_spins"] == spins
        assert magnetic_model_for_host(
            reloaded.project.magnetic_structure, reloaded_host
        ) == collinear_waves_model((0.0, 0.0, 0.5))

    def test_a_built_model_on_the_project_alone_is_kept_and_the_host_record_follows_the_spins(
        self,
        tmp_path: Path,
    ) -> None:
        service, document, host = _magnetic_host_document(tmp_path)
        service.set_host_magnetic_configuration(document, [1.0, -1.5], [0.0, 0.0, 0.25])
        built = _built_model_payload()
        document.project.magnetic_structure = built

        service.set_host_magnetic_configuration(document, [0.0, 2.0], [0.0, 0.0, 0.0])

        assert document.project.magnetic_structure == built
        assert host.properties["magnetic_structure"]["moments"] == [
            {
                "label": "O2",
                "atom_index": 1,
                "vector": [0.0, 0.0, 2.0],
                "coordinate_system": "cartesian",
            }
        ]
        assert service.structure_atomic_spins(host) == [0.0, 2.0]

        service.set_host_magnetic_configuration(document, [0.0, 0.0], [0.0, 0.0, 0.0])

        assert document.project.magnetic_structure == built
        assert "magnetic_structure" not in host.properties
        assert service.structure_atomic_spins(host) == [0.0, 0.0]

    def test_a_built_model_on_the_host_alone_is_kept(self, tmp_path: Path) -> None:
        service, document, host = _magnetic_host_document(tmp_path)
        built = _built_model_payload()
        host.properties["magnetic_structure"] = built
        document.project.magnetic_structure = None

        service.set_host_magnetic_configuration(document, [3.0, 0.0], [0.0, 0.0, 0.25])

        assert host.properties["magnetic_structure"] == built
        assert document.project.magnetic_structure is None
        assert magnetic_model_for_host(
            document.project.magnetic_structure, host
        ) == collinear_waves_model((0.0, 0.0, 0.5))

    def test_a_project_record_beside_a_built_host_model_follows_the_spins(
        self, tmp_path: Path
    ) -> None:
        # The project's spin record is what the Magnetic Fields page reads (it falls back to
        # the host spins); clearing it would put the host's built model in use instead.
        service, document, host = _magnetic_host_document(tmp_path)
        service.set_host_magnetic_configuration(document, [1.0, -1.5], [0.0, 0.0, 0.25])
        built = _built_model_payload()
        host.properties["magnetic_structure"] = built

        service.set_host_magnetic_configuration(document, [0.0, 2.0], [0.0, 0.0, 0.0])

        assert host.properties["magnetic_structure"] == built
        assert document.project.magnetic_structure["moments"] == [
            {
                "label": "O2",
                "atom_index": 1,
                "vector": [0.0, 0.0, 2.0],
                "coordinate_system": "cartesian",
            }
        ]
        (component,) = magnetic_model_for_host(document.project.magnetic_structure, host).components
        assert component.selector.values == (1,)

        service.set_host_magnetic_configuration(document, [0.0, 0.0], [0.0, 0.0, 0.0])

        assert host.properties["magnetic_structure"] == built
        assert document.project.magnetic_structure == {
            "propagation_vector": [0.0, 0.0, 0.0],
            "moments": [],
        }
        assert magnetic_model_for_host(document.project.magnetic_structure, host).components == ()
        assert not magnetic_fields_complete(document)
        assert service.structure_atomic_spins(host) == [0.0, 0.0]

    # --- active_host_entry and host_holds_work ---

    def test_the_active_host_entry_names_an_imported_or_relaxed_host_as_the_selector(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        assert active_host_entry(doc) is None

        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        imported = active_host_entry(doc)
        assert imported.short_label == imported.label == f"Original — {host.label}"

        relaxed = _relaxed_host_of_row(service, doc, "relax_1")
        service.set_active_host_structure(doc, relaxed.id)
        entry = active_host_entry(doc)
        assert entry.label == "Relaxed — relax_1 (2026-11-26)"
        assert entry.short_label == "Relaxed — relax_1"

    def test_a_host_the_selector_does_not_list_is_named_by_its_label(self, tmp_path: Path) -> None:
        _service, doc = _make_doc(tmp_path)
        orphan = Structure(
            label="Relaxed elsewhere",
            origin="pristine_relaxation",
            lattice_vectors=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
            species=["O"],
            fractional_positions=[[0, 0, 0]],
        )
        doc.structures[orphan.id] = orphan
        doc.project.host_structure_id = orphan.id

        entry = active_host_entry(doc)

        assert (entry.label, entry.short_label) == ("Relaxed elsewhere", "Relaxed elsewhere")

    def test_a_host_without_jobs_sites_or_supercells_holds_no_work(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host, other = _host_with_other(service, doc)
        # Work for the other host is not this host's.
        service.create_workflow_supercell_asset(
            doc, workflow_stage=None, host_structure_id=other.id, matrix=_DOUBLE
        )
        site = MuonSite(label="Mu 1", source_structure_id=other.id)
        doc.sites[site.id] = site

        assert not service.host_holds_work(doc, host.id)
        assert service.host_holds_work(doc, other.id)

    def test_a_site_generated_for_the_host_is_work_for_it(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host, other = _host_with_other(service, doc)
        site = MuonSite(label="Mu 1", source_structure_id=host.id)
        doc.sites[site.id] = site

        assert service.host_holds_work(doc, host.id)
        assert not service.host_holds_work(doc, other.id)

    def test_a_site_with_no_recorded_host_is_no_hosts_work(self, tmp_path: Path) -> None:
        """Such a site is not stamped with a host on a switch, so it does not belong to one."""

        service, doc = _make_doc(tmp_path)
        host, other = _host_with_other(service, doc)
        site = MuonSite(label="Mu 1")
        doc.sites[site.id] = site

        assert not service.host_holds_work(doc, host.id)
        assert not service.host_holds_work(doc, other.id)

    def test_the_relaxation_that_made_a_relaxed_host_is_work_for_its_input_host(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        relaxed = add_relaxed_host(doc, host=host)
        service.create_workflow_supercell_asset(
            doc, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE
        )
        site = MuonSite(label="Mu 1", source_structure_id=host.id)
        doc.sites[site.id] = site

        assert service.host_work(doc, host.id) == HostWork(sites=1, supercells=1, jobs=1)
        assert service.host_work(doc, relaxed.id) == HostWork()
        assert not HostWork()

    def test_a_saved_supercell_of_the_host_is_work_for_it(self, tmp_path: Path) -> None:
        service, doc = _make_doc(tmp_path)
        host, other = _host_with_other(service, doc)
        service.create_workflow_supercell_asset(
            doc, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE
        )

        assert service.host_holds_work(doc, host.id)
        assert not service.host_holds_work(doc, other.id)

    def test_a_job_configured_on_the_host_or_a_cell_built_from_it_is_work_for_it(
        self,
        tmp_path: Path,
    ) -> None:
        service, doc = _make_doc(tmp_path)
        host, other = _host_with_other(service, doc)
        job = make_job(label="cutoff_400")
        doc.jobs[job.id] = job
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="definition",
            input_structure_ids=[host.id],
            parameters={"job_ids_by_cutoff": {"400": str(job.id)}},
        )
        doc.calculations[definition.id] = definition
        assert service.host_holds_work(doc, host.id)
        assert not service.host_holds_work(doc, other.id)

        # A structure derived from the other host (not a saved supercell) leads to it.
        derived = Structure(
            label="Derived",
            origin="muon_relaxation",
            lattice_vectors=other.lattice_vectors,
            species=list(other.species),
            fractional_positions=[list(p) for p in other.fractional_positions],
            parent_structure_id=other.id,
        )
        doc.structures[derived.id] = derived
        definition.input_structure_ids = [derived.id]
        assert service.host_holds_work(doc, other.id)
        assert not service.host_holds_work(doc, host.id)

        # A definition whose jobs are gone binds no work.
        doc.jobs.pop(job.id)
        assert not service.host_holds_work(doc, other.id)

    def test_a_job_run_in_a_saved_supercell_is_work_for_the_cells_host(
        self, tmp_path: Path
    ) -> None:
        """A saved supercell copies its host's origin; its jobs still belong to the host."""

        service, doc = _make_doc(tmp_path)
        host, other = _host_with_other(service, doc)
        cell = service.create_workflow_supercell_asset(
            doc, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE
        )
        assert cell.origin == host.origin
        job = make_job(label="cutoff_400")
        doc.jobs[job.id] = job
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="definition",
            input_structure_ids=[cell.id],
            parameters={"job_ids_by_cutoff": {"400": str(job.id)}},
        )
        doc.calculations[definition.id] = definition

        assert service.host_work(doc, host.id) == HostWork(supercells=1, jobs=1)
        assert service.host_work(doc, other.id) == HostWork()

    def test_schema_9_pins_become_stopping_site_records_on_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.muon_sites_summary import (
            muon_sites_summary_snapshots,
            pinned_muon_sites,
        )

        root = tmp_path / "schema_v9.mufinder"
        shutil.copytree(_SCHEMA_9_SUMMARY_FIXTURE, root)
        # The muonium pin names an analysis with no grouping; add one naming no analysis.
        manifest = json.loads((root / "project.json").read_text())
        manifest["muon_sites_summary"]["orphan"] = {"workspace_id": str(uuid4()), "sites": []}
        (root / "project.json").write_text(json.dumps(manifest))
        service = ProjectService()

        migrated = service.load_project(root)

        assert service.unsaved_changes(migrated) is UnsavedChanges.TIDYING
        # Pins on a missing or ungrouped analysis are dropped; the rest keep their header.
        assert list(muon_sites_summary_snapshots(migrated)) == [POSITIVE_MUON_CHARGE_STATE]
        assert "sites" not in muon_sites_summary_snapshots(migrated)[POSITIVE_MUON_CHARGE_STATE]
        # The summary follows the analysis's grouping, not the frozen copy.
        sites = {site.label: site for site in migrated.sites.values()}
        pinned = pinned_muon_sites(migrated, POSITIVE_MUON_CHARGE_STATE)
        assert [site.representative_job_id for site in pinned] == [
            relaxation_job_id(migrated, sites["low_a"]),
            relaxation_job_id(migrated, sites["high"]),
        ]
        assert [site.wyckoff_label for site in pinned] == ["8c", "4b"]
        assert len(migrated.stopping_sites) == 3

        service.save_project(migrated)
        saved = {path.stem for path in (root / "entities" / "stopping_sites").glob("*.json")}
        assert saved == {str(site_id) for site_id in migrated.stopping_sites}

        reloaded = service.load_project(root)
        assert service.unsaved_changes(reloaded) is UnsavedChanges.NONE
        assert reloaded.stopping_sites == migrated.stopping_sites

        written: list[tuple[str, str]] = []
        original = ProjectStore.write_entity

        def spy(self, entity_type: str, entity_id: str, payload: dict):
            written.append((entity_type, entity_id))
            return original(self, entity_type, entity_id, payload)

        monkeypatch.setattr(ProjectStore, "write_entity", spy)
        service.save_project(reloaded)
        assert written == []

    def test_a_stopping_site_removed_on_load_is_pruned_by_the_next_save(
        self, tmp_path: Path
    ) -> None:
        from mufinder.domain.models import STOPPING_SITE_SINGLE_RELAXATION_ORIGIN, StoppingSite
        from tests.support.muon_sites import two_site_project

        service = ProjectService()
        doc = service.create_project(tmp_path / "prune.mufinder", "Prune")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        two_site_project(doc, host)
        service.save_project(doc)
        obsolete = StoppingSite(
            origin_kind=STOPPING_SITE_SINGLE_RELAXATION_ORIGIN, representative_job_id=uuid4()
        )
        path = doc.project_root / "entities" / "stopping_sites" / f"{obsolete.id}.json"
        path.write_text(json.dumps(to_jsonable(obsolete)))

        loaded = service.load_project(doc.project_root)

        assert obsolete.id not in loaded.stopping_sites
        assert service.unsaved_changes(loaded) is UnsavedChanges.ROUTINE
        service.save_project(loaded)
        assert not path.exists()
        assert (
            service.unsaved_changes(service.load_project(doc.project_root)) is UnsavedChanges.NONE
        )

    def test_a_pin_dropped_on_load_is_saved_quietly(self, tmp_path: Path) -> None:
        from tests.support.muon_sites import two_site_project

        service = ProjectService()
        doc = service.create_project(tmp_path / "pin.mufinder", "Pin")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        two_site_project(doc, host)
        service.save_project(doc)
        manifest_path = doc.project_root / "project.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["muon_sites_summary"] = {"muonium": {"workspace_id": str(uuid4())}}
        manifest_path.write_text(json.dumps(manifest))

        loaded = service.load_project(doc.project_root)

        assert loaded.project.muon_sites_summary == {}
        assert service.unsaved_changes(loaded) is UnsavedChanges.ROUTINE
        service.save_project(loaded)
        assert json.loads(manifest_path.read_text())["muon_sites_summary"] == {}

    def test_load_schema_11_project_migrates_legacy_magnetic_workspaces_before_stripping(
        self,
        tmp_path: Path,
    ) -> None:
        """Projects saved at schema 11 with legacy magnetic ui_state migrate before retired keys drop."""

        from mufinder.domain.models import PROJECT_SCHEMA_VERSION
        from mufinder.science.magnetic_structure import (
            AtomSelector,
            MagneticStructureModel,
            build_collinear_component,
        )
        from mufinder.services.magnetic_field_results import (
            MAGNETIC_FIELD_PAGE_OWNER,
            store_magnetic_field_results,
        )
        from mufinder.services.polarisation_simulations import field_sources
        from tests.support.field_results import field_result

        service = ProjectService()
        root = tmp_path / "schema11_legacy_magnetic.mufinder"
        doc = service.create_project(root, "Schema11Legacy")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        model = MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="O moment",
                    selector=AtomSelector.all(),
                    q_coeff=(0.0, 0.0, 0.0),
                    moment=(0.0, 0.0, 1.5),
                ),
            )
        )
        doc.project.magnetic_structure = model.to_json()
        ws_id = "ws-legacy-1"
        store_magnetic_field_results(
            doc,
            MAGNETIC_FIELD_PAGE_OWNER,
            {
                "magnetic_field_results": {
                    "kind": "commensurate",
                    "results": [
                        field_result(
                            (0.0, 0.0, 0.12), label="site 1", position=(0.5, 0.0, 0.0)
                        ).to_json()
                    ],
                }
            },
        )
        store_magnetic_field_results(
            doc,
            ws_id,
            {
                "magnetic_field_results": {
                    "kind": "commensurate",
                    "results": [
                        field_result(
                            (0.0, 0.0, 0.24), label="site 1", position=(0.0, 0.5, 0.5)
                        ).to_json()
                    ],
                }
            },
        )
        service.save_project(doc)
        # Write a schema-11 state.json containing legacy Wave 3–4 magnetic keys.
        state_path = root / "state.json"
        state_path.write_text(
            json.dumps(
                {
                    "magnetic_field_form": {
                        "demag_shape": "sphere",
                        "selected_muon_site": {
                            "source": "custom",
                            "label": "Page site",
                            "fractional_position": [0.5, 0.0, 0.0],
                        },
                    },
                    "magnetic_field_workspaces": [
                        {
                            "id": ws_id,
                            "title": "Workspace site",
                            "form": {
                                "demag_shape": "none",
                                "selected_muon_site": {
                                    "source": "custom",
                                    "label": "Workspace site",
                                    "fractional_position": [0.0, 0.5, 0.5],
                                },
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        manifest = json.loads((root / "project.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION

        loaded = service.load_project(root)

        assert len(loaded.magnetic_structures) == 1
        assert len(loaded.magnetic_samples) == 1
        labels = {row.label for row in loaded.magnetic_field_rows.values()}
        assert labels == {"Page site", "Workspace site"}
        assert "magnetic_field_form" not in loaded.ui_state
        assert "magnetic_field_workspaces" not in loaded.ui_state
        sources = field_sources(loaded)
        assert {source.title for source in sources} == {"Page site", "Workspace site"}

        service.save_project(loaded)
        saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        assert "magnetic_field_form" not in saved_state
        assert "magnetic_field_workspaces" not in saved_state
        reloaded = service.load_project(root)
        assert {row.label for row in reloaded.magnetic_field_rows.values()} == {
            "Page site",
            "Workspace site",
        }

    def test_load_skips_stale_site_pruning_when_magnetic_finalization_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When magnetic finalization fails on load, stale stopping sites survive so retry can bind them."""

        from mufinder.domain.models import STOPPING_SITE_SINGLE_RELAXATION_ORIGIN, StoppingSite
        import mufinder.services.magnetic_field_rows as rows_module
        from mufinder.services.stopping_sites import STALE_RELAXATION_REASON

        service = ProjectService()
        root = tmp_path / "retry_stale_site.mufinder"
        doc = service.create_project(root, "RetryStale")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        service.save_project(doc)

        orphan_site = StoppingSite(
            name="Legacy site",
            host_structure_id=host.id,
            fractional_position=[0.25, 0.25, 0.25],
            origin_kind=STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
            representative_job_id=uuid4(),
            stale_reason=STALE_RELAXATION_REASON,
        )
        site_dir = root / "entities" / "stopping_sites"
        site_dir.mkdir(parents=True, exist_ok=True)
        (site_dir / f"{orphan_site.id}.json").write_text(
            json.dumps(to_jsonable(orphan_site)), encoding="utf-8"
        )
        manifest_path = root / "project.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["schema_version"] = 10
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        (root / "state.json").write_text(
            json.dumps(
                {
                    "magnetic_field_form": {
                        "demag_shape": "none",
                        "selected_muon_site": {
                            "source": "muon_relaxation",
                            "label": "Legacy site",
                            "fractional_position": [0.25, 0.25, 0.25],
                            "stopping_site_id": str(orphan_site.id),
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setattr(
            rows_module,
            "finalize_migrated_magnetic_field_entities",
            lambda _doc, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        loaded = service.load_project(root)

        assert orphan_site.id in loaded.stopping_sites
        assert "magnetic_field_form" in loaded.ui_state
        assert any("Magnetic Fields" in warning for warning in loaded.integrity_warnings)

    def test_load_reconciles_newer_legacy_edits_into_existing_schema11_durable_rows(
        self,
        tmp_path: Path,
    ) -> None:
        """Schema-11 projects with BOTH durable rows and newer legacy UI edits preserve the edits."""

        from mufinder.domain.models import PROJECT_SCHEMA_VERSION
        from mufinder.science.magnetic_structure import (
            AtomSelector,
            MagneticStructureModel,
            build_collinear_component,
        )
        from mufinder.services.magnetic_field_results import MAGNETIC_FIELD_PAGE_OWNER
        from mufinder.services.magnetic_field_rows import (
            MagneticFieldRowStatus,
            add_manual_row,
            magnetic_field_row_status,
            store_row_field_result,
        )
        from mufinder.services.magnetic_structures import create_magnetic_structure
        from mufinder.services.polarisation_simulations import field_sources
        from tests.support.field_results import field_result

        service = ProjectService()
        root = tmp_path / "schema11_both_durable_and_legacy.mufinder"
        doc = service.create_project(root, "Schema11Reconcile")
        host = silicon_oxide_host()
        service.add_structure(doc, host)
        doc.project.host_structure_id = host.id
        model = MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="O moment",
                    selector=AtomSelector.all(),
                    q_coeff=(0.0, 0.0, 0.0),
                    moment=(0.0, 0.0, 1.5),
                ),
            )
        )
        doc.project.magnetic_structure = model.to_json()
        mag_struct = create_magnetic_structure(doc, name="Host FM", model=model)

        ws_id = "ws-wave3-1"
        page_row = add_manual_row(
            doc,
            (0.5, 0.0, 0.0),
            label="Page site",
            magnetic_structure_id=mag_struct.id,
            contact_coupling=0.0,
        )
        page_row.legacy_owner = MAGNETIC_FIELD_PAGE_OWNER
        store_row_field_result(
            doc,
            page_row.id,
            kind="commensurate",
            results=[
                field_result((0.0, 0.0, 0.12), label="site 1", position=(0.5, 0.0, 0.0)).to_json()
            ],
        )

        ws_row = add_manual_row(
            doc,
            (0.0, 0.5, 0.5),
            label="Old workspace title",
            magnetic_structure_id=mag_struct.id,
            contact_coupling=0.0,
        )
        ws_row.legacy_owner = ws_id
        store_row_field_result(
            doc,
            ws_row.id,
            kind="commensurate",
            results=[
                field_result((0.0, 0.0, 0.24), label="site 1", position=(0.0, 0.5, 0.5)).to_json()
            ],
        )
        assert page_row.calculated_fingerprint is not None
        assert ws_row.calculated_fingerprint is not None
        service.save_project(doc)

        # Simulate a Wave 3/4 build continuing to save newer edits into legacy state.json keys.
        state_path = root / "state.json"
        state_path.write_text(
            json.dumps(
                {
                    "magnetic_field_form": {
                        "demag_shape": "sphere",
                        "hyperfine_coupling": -0.35,
                        "selected_muon_site": {
                            "source": "custom",
                            "label": "Page site",
                            "fractional_position": [0.5, 0.25, 0.0],
                        },
                        "dipolar_tensor_selector": {
                            "mode": "selector",
                            "include_equivalent_sites": True,
                            "selector": {"kind": "species", "values": ["O"]},
                        },
                        "nuclear_relaxation_options": {
                            "mode": "tf_single_crystal",
                            "direction": [1.0, 0.0, 0.0],
                            "include_quadrupolar": False,
                            "use_distortion_correction": False,
                        },
                    },
                    "magnetic_field_workspaces": [
                        {
                            "id": ws_id,
                            "title": "Updated workspace",
                            "form": {
                                "demag_shape": "none",
                                "hyperfine_coupling": 0.42,
                                "selected_muon_site": {
                                    "source": "custom",
                                    "label": "Updated workspace",
                                    "fractional_position": [0.0, 0.5, 0.5],
                                },
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        manifest = json.loads((root / "project.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION

        loaded = service.load_project(root)

        # Same durable row IDs are updated in place (no duplicate rows).
        assert set(loaded.magnetic_field_rows) == {page_row.id, ws_row.id}
        reloaded_page = loaded.magnetic_field_rows[page_row.id]
        reloaded_ws = loaded.magnetic_field_rows[ws_row.id]

        assert reloaded_page.contact_coupling == pytest.approx(-0.35)
        assert reloaded_page.manual_fractional_position == pytest.approx((0.5, 0.25, 0.0))
        assert reloaded_page.sample_id is not None
        assert reloaded_page.dipolar_tensor_selector["include_equivalent_sites"] is True
        assert reloaded_page.dipolar_tensor_selector["selector"] == {
            "kind": "species",
            "values": ["O"],
        }
        assert reloaded_page.nuclear_relaxation_options["mode"] == "tf_single_crystal"

        assert reloaded_ws.contact_coupling == pytest.approx(0.42)
        assert reloaded_ws.label == "Updated workspace"

        # Both diverged rows MUST stay out of date (never stamped with a stale fingerprint!).
        assert reloaded_page.calculated_fingerprint is None
        assert reloaded_ws.calculated_fingerprint is None
        assert magnetic_field_row_status(loaded, reloaded_page) is MagneticFieldRowStatus.EDITED
        assert magnetic_field_row_status(loaded, reloaded_ws) is MagneticFieldRowStatus.EDITED
        assert field_sources(loaded) == []

        # Retired keys stripped only after successful reconciliation & finalization.
        assert "magnetic_field_form" not in loaded.ui_state
        assert "magnetic_field_workspaces" not in loaded.ui_state

        # Secondary calculator settings round-trip through save/load cleanly.
        service.save_project(loaded)
        again = service.load_project(root)
        assert (
            again.magnetic_field_rows[page_row.id].dipolar_tensor_selector
            == reloaded_page.dipolar_tensor_selector
        )
        assert (
            again.magnetic_field_rows[page_row.id].nuclear_relaxation_options
            == reloaded_page.nuclear_relaxation_options
        )

    @pytest.mark.parametrize(
        "migration_pending", [False, True], ids=["current", "migration-pending"]
    )
    def test_saving_job_records_writes_those_jobs_and_their_runs_and_nothing_else(
        self, tmp_path: Path, migration_pending: bool
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "records.mufinder", "Records")

        def add(label: str) -> Job:
            return service.add_job(
                doc,
                label=label,
                workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
                calc_type="castep_convergence_cutoff",
                execution_target="alpha",
            )

        sent, other = add("sent"), add("other")
        service.save_project(doc)
        never_saved = add("never_saved")
        for job in (sent, other):
            service.submit_job(job)
        service.mark_job_active(sent, JobActivity.QUEUED, remote_job_id="4242")
        run = CalculationRun(job_id=sent.id, status=JobStatus.ACTIVE)
        doc.runs[run.id] = run
        doc.ui_state["unrelated_edit"] = True
        doc.pending_migration_save = migration_pending

        service.save_job_records(doc, [sent.id, never_saved.id])

        on_disk = ProjectService().load_project(doc.project_root)
        assert "unrelated_edit" not in on_disk.ui_state
        assert never_saved.id not in on_disk.jobs
        assert on_disk.jobs[other.id].status == JobStatus.DEFINED
        if migration_pending:
            # Such a project is written whole or not at all.
            assert on_disk.jobs[sent.id].status == JobStatus.DEFINED
            assert run.id not in on_disk.runs
        else:
            assert on_disk.jobs[sent.id].remote_job_id == "4242"
            assert on_disk.runs[run.id].job_id == sent.id
        # Everything else is still unsaved.
        assert service.unsaved_changes(doc) is UnsavedChanges.UI_STATE

    @pytest.mark.parametrize(
        "migration_pending", [False, True], ids=["current", "migration-pending"]
    )
    def test_saving_job_records_deletes_settled_removed_jobs_and_runs_only(
        self, tmp_path: Path, migration_pending: bool
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "removed_records.mufinder", "RemovedRecords")
        removed = service.add_job(
            doc,
            label="removed_in_flight",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="alpha",
        )
        kept = service.add_job(
            doc,
            label="kept",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="alpha",
        )
        service.submit_job(removed)
        run = CalculationRun(job_id=removed.id, status=JobStatus.ACTIVE)
        doc.runs[run.id] = run
        service.save_project(doc)

        # Settle the waiting removal in memory alongside an unrelated UI edit that will be discarded.
        doc.runs.pop(run.id)
        doc.jobs.pop(removed.id)
        doc.ui_state["unrelated_edit"] = True
        doc.pending_migration_save = migration_pending

        service.save_job_records(doc, [removed.id])

        on_disk = ProjectService().load_project(doc.project_root)
        assert "unrelated_edit" not in on_disk.ui_state
        assert kept.id in on_disk.jobs
        assert on_disk.integrity_warnings == []
        if migration_pending:
            assert removed.id in on_disk.jobs
            assert run.id in on_disk.runs
        else:
            assert removed.id not in on_disk.jobs
            assert run.id not in on_disk.runs
            # Calling again once deleted is an idempotent no-op.
            service.save_job_records(doc, [removed.id])
            assert removed.id not in ProjectService().load_project(doc.project_root).jobs

    def test_saving_job_records_keeps_deleted_job_on_disk_if_result_still_references_its_run(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "referenced_run.mufinder", "ReferencedRun")
        job = service.add_job(
            doc,
            label="has_result",
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="alpha",
        )
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        result = Result(calculation_run_id=run.id, result_type=job.calc_type, data={})
        run.result_id = result.id
        doc.runs[run.id] = run
        doc.results[result.id] = result
        service.save_project(doc)

        doc.runs.pop(run.id)
        doc.jobs.pop(job.id)
        service.save_job_records(doc, [job.id])

        on_disk = ProjectService().load_project(doc.project_root)
        assert job.id in on_disk.jobs
        assert run.id in on_disk.runs
        assert on_disk.integrity_warnings == []

    def test_persisted_grid_and_supercell_names_and_castep_inputs_keep_ascii_bytes(
        self,
        tmp_path: Path,
    ) -> None:
        """Persisted asset labels, sweep keys, job names, provenance and CASTEP inputs stay ASCII."""

        from mufinder.services.convergence_sweeps import sweep_stage_for
        from mufinder.workflow.bridge import structure_to_spec
        from mufinder.workflow.convergence import expand_convergence_sweep_jobs
        from mufinder.workflow.output import write_job_directory

        service, doc, host = _document_with_host(tmp_path, "persisted_ascii")
        supercell = service.create_workflow_supercell_asset(
            doc,
            workflow_stage=None,
            host_structure_id=host.id,
            matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        )
        service.set_recommended_kpoint_grid(
            doc,
            (4, 4, 6),
            lattice_vectors=host.lattice_vectors,
            method=CONVERGED_DEFAULT_METHOD,
            cell_id=str(host.id),
        )
        specs = expand_convergence_sweep_jobs(
            structure=structure_to_spec(host),
            sweep_parameter="kpoint_mp_grid",
            sweep_values=[(4, 4, 6)],
            name_prefix="Sweep_1",
        )
        (spec,) = specs
        assert spec.name == "Sweep_1_kgrid_4x4x6"

        job = service.add_job(
            doc,
            label=spec.name,
            workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
            calc_type="castep_convergence_kpoint",
        )
        mapping_key = sweep_stage_for(WorkflowStage.CONVERGENCE_KPOINT).mapping_key((4, 4, 6))
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
            calc_type="castep_convergence_kpoint",
            parameters={"job_ids_by_grid": {mapping_key: str(job.id)}},
        )
        doc.calculations[definition.id] = definition

        job_dir = write_job_directory(spec, doc.project_root / "files" / "convergence_kpoint")
        service.save_project(doc)

        # Persisted JSON files keep exact ASCII identifiers and provenance wording.
        supercell_json = json.loads(
            (doc.project_root / "entities" / "structures" / f"{supercell.id}.json").read_text(
                encoding="utf-8"
            )
        )
        assert supercell_json["label"] == "2x2x2 supercell"

        calc_json = json.loads(
            (doc.project_root / "entities" / "calculations" / f"{definition.id}.json").read_text(
                encoding="utf-8"
            )
        )
        assert calc_json["parameters"]["job_ids_by_grid"] == {"4x4x6": str(job.id)}

        provenance_bytes = (doc.project_root / "provenance.jsonl").read_bytes()
        assert b"Set project recommended k-point grid to 4x4x6" in provenance_bytes
        assert "\N{MULTIPLICATION SIGN}".encode("utf-8") not in provenance_bytes

        # Written CASTEP inputs keep exact deterministic ASCII bytes.
        cell_bytes = (job_dir / "Sweep_1_kgrid_4x4x6.cell").read_bytes()
        param_bytes = (job_dir / "Sweep_1_kgrid_4x4x6.param").read_bytes()
        assert cell_bytes == (
            b"%BLOCK LATTICE_CART\n"
            b"ang\n"
            b"10 0 0\n"
            b"0 10 0\n"
            b"0 0 10\n"
            b"%ENDBLOCK LATTICE_CART\n\n"
            b"%BLOCK POSITIONS_FRAC\n"
            b"O 0 0 0\n"
            b"Si 0.5 0.5 0.5\n"
            b"O 0.25 0.25 0.25\n"
            b"%ENDBLOCK POSITIONS_FRAC\n\n"
            b"KPOINT_MP_GRID 4 4 6\n"
        )
        assert param_bytes == b"\n"
        for written in sorted(doc.project_root.rglob("*")):
            if written.is_file():
                assert "\N{MULTIPLICATION SIGN}".encode("utf-8") not in written.read_bytes()
