"""Tests for project document row-key and row-label lookups."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import CalculationDefinition, MuonSite, Structure
from mufinder.services.project_document import (
    job_row_key,
    job_row_label,
    pristine_host_structure,
    stage_row_labels,
)
from tests.support.jobs import empty_project_document, make_job
from tests.support.structures import silicon_oxide_host


def test_hyperfine_coupling_row_lookups_resolve_site_labels_and_charge_suffixes(
    tmp_path: Path,
) -> None:
    doc = empty_project_document(tmp_path)
    site_a = MuonSite(label="Site A")
    site_b = MuonSite(label="Site B")
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    primary = make_job(
        "hyperfine_Site_A",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="castep_hyperfine",
    )
    second_charge = make_job(
        "hyperfine_Site_A_muonium",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="castep_hyperfine",
    )
    unbound = make_job(
        "hyperfine_orphan",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="castep_hyperfine",
    )
    for job in (primary, second_charge, unbound):
        doc.jobs[job.id] = job

    primary_key = str(site_a.id)
    second_key = f"{site_a.id}:muonium"
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="castep_hyperfine_set",
        parameters={
            "job_ids_by_label": {
                primary_key: str(primary.id),
                second_key: str(second_charge.id),
                # A second binding must not replace the label that job_row_label sees.
                str(site_b.id): str(primary.id),
            }
        },
    )
    doc.calculations[definition.id] = definition

    assert job_row_key(doc, primary) == primary_key
    assert job_row_key(doc, second_charge) == second_key
    assert job_row_key(doc, unbound) is None

    assert job_row_label(doc, primary) == "Site A"
    assert job_row_label(doc, second_charge) == "Site A_muonium"
    assert job_row_label(doc, unbound) is None

    assert stage_row_labels(doc, WorkflowStage.HYPERFINE_COUPLING) == {
        str(primary.id): "Site A",
        str(second_charge.id): "Site A_muonium",
    }


def test_project_document_reexports_definition_job_mappings() -> None:
    from mufinder.domain.workflows import (
        DEFINITION_JOB_MAPPINGS as DOMAIN_DEFINITION_JOB_MAPPINGS,
    )
    from mufinder.services.project_document import DEFINITION_JOB_MAPPINGS

    assert DEFINITION_JOB_MAPPINGS == DOMAIN_DEFINITION_JOB_MAPPINGS


def test_pristine_host_structure_returns_none_without_document_or_host(tmp_path: Path) -> None:
    assert pristine_host_structure(None) is None
    doc = empty_project_document(tmp_path)
    assert pristine_host_structure(doc) is None


def test_pristine_host_structure_returns_regular_imported_host(tmp_path: Path) -> None:
    doc = empty_project_document(tmp_path)
    host = silicon_oxide_host(label="Original")
    doc.structures[host.id] = host
    doc.project.host_structure_id = host.id

    assert pristine_host_structure(doc) is host


def test_pristine_host_structure_walks_promoted_relaxed_parents(tmp_path: Path) -> None:
    doc = empty_project_document(tmp_path)
    original = silicon_oxide_host(label="Original", origin="imported")
    first = silicon_oxide_host(
        label="Relaxed 1",
        origin="pristine_relaxation",
        parent_structure_id=original.id,
    )
    second = silicon_oxide_host(
        label="Relaxed 2",
        origin="pristine_relaxation",
        parent_structure_id=first.id,
    )
    for structure in (original, first, second):
        doc.structures[structure.id] = structure

    doc.project.host_structure_id = first.id
    assert pristine_host_structure(doc) is original

    doc.project.host_structure_id = second.id
    assert pristine_host_structure(doc) is original


def test_pristine_host_structure_handles_missing_parent_and_cycles(tmp_path: Path) -> None:
    doc = empty_project_document(tmp_path)
    orphan_parent = silicon_oxide_host(
        label="Orphan parent",
        origin="pristine_relaxation",
        parent_structure_id=uuid4(),
    )
    child = silicon_oxide_host(
        label="Child",
        origin="pristine_relaxation",
        parent_structure_id=orphan_parent.id,
    )
    doc.structures[orphan_parent.id] = orphan_parent
    doc.structures[child.id] = child
    doc.project.host_structure_id = child.id
    assert pristine_host_structure(doc) is orphan_parent

    cycle_a = Structure(label="Cycle A", origin="pristine_relaxation")
    cycle_b = Structure(
        label="Cycle B",
        origin="pristine_relaxation",
        parent_structure_id=cycle_a.id,
    )
    cycle_a.parent_structure_id = cycle_b.id
    doc.structures[cycle_a.id] = cycle_a
    doc.structures[cycle_b.id] = cycle_b
    doc.project.host_structure_id = cycle_a.id
    assert pristine_host_structure(doc) is cycle_b

    self_cycle = Structure(label="Self", origin="pristine_relaxation")
    self_cycle.parent_structure_id = self_cycle.id
    doc.structures[self_cycle.id] = self_cycle
    doc.project.host_structure_id = self_cycle.id
    assert pristine_host_structure(doc) is self_cycle


def test_pristine_host_structure_preserves_legacy_promoted_host_with_existing_definition(
    tmp_path: Path,
) -> None:
    doc = empty_project_document(tmp_path)
    original = silicon_oxide_host(label="Original", origin="imported")
    promoted = silicon_oxide_host(
        label="Relaxed 1",
        origin="pristine_relaxation",
        parent_structure_id=original.id,
    )
    doc.structures[original.id] = original
    doc.structures[promoted.id] = promoted
    doc.project.host_structure_id = promoted.id

    # Without a pristine definition targeting the promoted host, walks to original.
    assert pristine_host_structure(doc) is original

    # Legacy project with a pristine definition directly targeting the promoted host stays on it.
    legacy_def = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
        input_structure_ids=[promoted.id],
    )
    doc.calculations[legacy_def.id] = legacy_def
    assert pristine_host_structure(doc) is promoted
