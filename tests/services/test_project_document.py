"""Tests for project document row-key and row-label lookups."""

from __future__ import annotations

from pathlib import Path

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import CalculationDefinition, MuonSite
from mufinder.services.project_document import (
    job_row_key,
    job_row_label,
    stage_row_labels,
)
from tests.support.jobs import empty_project_document, make_job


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
