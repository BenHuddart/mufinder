"""Factories for relaxed muon sites and the clustered analyses pinned from them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mufinder.domain.charge_states import (
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    muon_charge_state_prefix,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, MuonSite, Result, Structure
from mufinder.services.analysis_workspaces import set_analysis_workspaces
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.muon_sites_summary import (
    build_muon_sites_summary_snapshot,
    store_muon_sites_summary_snapshot,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_service import ProjectService
from tests.support.structures import host_structure

POSITIVE_RELAXATION_CALC_TYPE = "castep_positivemuon_relaxation"
MUONIUM_RELAXATION_CALC_TYPE = "castep_muonium_relaxation"


def host_project(
    tmp_path: Path, name: str = "Sites"
) -> tuple[ProjectService, ProjectDocument, Structure]:
    """Return ``(service, document, host)``: a new project with an active test host."""

    service = ProjectService()
    document = service.create_project(tmp_path / f"{name.lower()}.mufinder", name)
    host = host_structure()
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    return service, document, host


def add_relaxed_muon_site(
    doc: ProjectDocument,
    *,
    label: str,
    charge_calc_type: str = POSITIVE_RELAXATION_CALC_TYPE,
    species: Sequence[str] = ("Si", "H:mu"),
    total_energy: float = -100.0,
) -> MuonSite:
    """Add one eligible relaxed muon source whose site stores the absolute total energy."""

    positions = [[0.1 * index, 0.0, 0.0] for index in range(len(species) - 1)] + [
        [0.25, 0.25, 0.25]
    ]
    relaxed = Structure(
        label=f"{label} relaxed",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=list(species),
        fractional_positions=positions,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed.id] = relaxed
    job = Job(
        label=f"relax-{label}",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=charge_calc_type,
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job.id] = job
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result = Result(
        calculation_run_id=run.id,
        result_type=job.calc_type,
        data={"total_energy": total_energy},
        derived_structure_ids=[relaxed.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = MuonSite(
        label=label, status="relaxed", relaxation_run_id=run.id, total_energy_eV=total_energy
    )
    doc.sites[site.id] = site
    return site


def attach_completed_relaxation_result(
    doc: ProjectDocument,
    host: Structure,
    site: MuonSite,
    job: Job,
    *,
    position: tuple[float, float, float] = (0.25, 0.25, 0.25),
    total_energy: float = -100.0,
) -> Result:
    """Attach a completed relaxation structure, run, and result to an existing ``site`` and ``job``."""

    relaxed = Structure(
        label=f"{site.label} relaxed",
        origin="muon_relaxation",
        lattice_vectors=host.lattice_vectors,
        species=[*host.species, "H:mu"],
        fractional_positions=[*host.fractional_positions, list(position)],
        parent_structure_id=host.id,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )
    doc.structures[relaxed.id] = relaxed
    run = CalculationRun(
        job_id=job.id, run_index=1, status=JobStatus.COMPLETED, convergence_achieved=True
    )
    result = Result(
        calculation_run_id=run.id,
        result_type=job.calc_type,
        derived_structure_ids=[relaxed.id],
        data={"total_energy": total_energy},
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site.status = "relaxed"
    site.relaxation_run_id = run.id
    site.relaxed_fractional_position = list(position)
    site.total_energy_eV = total_energy
    job.status = JobStatus.COMPLETED
    return result


def relaxation_job_id(doc: ProjectDocument, site: MuonSite) -> UUID:
    """Return the id of the muon-relaxation job that produced ``site``."""

    run = doc.runs[site.relaxation_run_id]
    assert run.job_id is not None
    return run.job_id


def remove_relaxation_jobs(doc: ProjectDocument, *sites: MuonSite) -> None:
    """Remove the relaxation jobs of ``sites`` as a row removal does, in one clean-up."""

    cleanup = JobFileCleanup(
        document_getter=lambda: doc,
        job_output_directory=lambda _job: None,
        job_seed_name=lambda job: job.label,
    )
    jobs = [doc.jobs[relaxation_job_id(doc, site)] for site in sites]
    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in jobs],
        choose_disposition=pytest.fail,
        stop_on_error=True,
    )
    assert outcome.completed


def bind_muon_relaxation_row(
    doc: ProjectDocument, site: MuonSite, job: Job, charge_state: str
) -> None:
    """Bind ``job`` to ``site`` by a muon-relaxation row in ``charge_state``.

    Models a start relaxed in a second charge state: the site's own link stays
    on its first relaxation and the row records this one.
    """

    host_id = doc.project.host_structure_id
    assert host_id is not None
    ProjectService().register_muon_relaxation_definition(
        doc,
        input_structure_id=host_id,
        parameters={
            "rows": [
                {
                    "site_id": str(site.id),
                    "label": site.label,
                    "initial_fractional_position": list(site.initial_fractional_position),
                    "charge_state": charge_state,
                }
            ]
        },
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label={f"{muon_charge_state_prefix(charge_state)}:{site.label}": str(job.id)},
    )


def add_second_charge_state_relaxation(
    doc: ProjectDocument,
    site: MuonSite,
    *,
    charge_state: str,
    species: Sequence[str] = ("Si", "H:mu"),
    total_energy: float = -100.0,
) -> tuple[Job, str]:
    """Attach a completed relaxation of ``site`` in another charge state and return ``(job, key)``.

    Creates a relaxed structure on the active host (when one is set), a
    completed muon-relaxation job/run/result in ``charge_state``, binds it to
    ``site`` via :func:`bind_muon_relaxation_row`, and returns the job and its
    charge-qualified source key ``"{site.id}:{charge-state prefix}"``.
    """

    calc_type = (
        MUONIUM_RELAXATION_CALC_TYPE
        if charge_state == MUONIUM_CHARGE_STATE
        else POSITIVE_RELAXATION_CALC_TYPE
    )
    scratch = add_relaxed_muon_site(
        doc,
        label=f"scratch_{muon_charge_state_prefix(charge_state)}",
        charge_calc_type=calc_type,
        species=species,
        total_energy=total_energy,
    )
    run = doc.runs[scratch.relaxation_run_id]
    assert run.result_id is not None and run.job_id is not None
    result = doc.results[run.result_id]
    if doc.project.host_structure_id is not None and result.derived_structure_ids:
        doc.structures[
            result.derived_structure_ids[0]
        ].parent_structure_id = doc.project.host_structure_id
    job = doc.jobs[run.job_id]
    del doc.sites[scratch.id]
    bind_muon_relaxation_row(doc, site, job, charge_state)
    return job, f"{site.id}:{muon_charge_state_prefix(charge_state)}"


@dataclass(frozen=True)
class ClusterSpec:
    """One cluster of a clustered analysis workspace."""

    cluster_index: int
    representative_job_id: UUID
    fractional_position: tuple[float, float, float] = (0.25, 0.25, 0.25)
    relative_energy_ev: float | None = 0.0
    wyckoff_label: str = ""


def clustered_workspace(
    host: Structure,
    clusters: Sequence[ClusterSpec],
    *,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
    name: str = "Analysis",
) -> dict[str, object]:
    """Return a relaxation-analysis workspace dict with a clustering result."""

    return {
        "id": str(uuid4()),
        "name": name,
        "charge_state": charge_state,
        "host_structure_id": str(host.id),
        "job_ids": sorted({str(cluster.representative_job_id) for cluster in clusters}),
        "clustering": {
            "result": {
                "clusters": [
                    {
                        "cluster_index": cluster.cluster_index,
                        "size": 1,
                        "representative_job_id": str(cluster.representative_job_id),
                        "representative_fractional_position": list(cluster.fractional_position),
                        "minimum_relative_energy_ev": cluster.relative_energy_ev,
                    }
                    for cluster in clusters
                ],
                "wyckoff_assignments": [
                    {
                        "cluster_index": cluster.cluster_index,
                        "match": {"label": cluster.wyckoff_label},
                    }
                    for cluster in clusters
                    if cluster.wyckoff_label
                ],
            }
        },
    }


def with_one_cluster(workspace: dict[str, object]) -> dict[str, object]:
    """Return ``workspace`` grouped into one cluster, so a summary pin on it is kept.

    The cluster's representative is a job the project does not hold, so its
    stopping site is stale; enough for tests of how pins are stored and moved.
    """

    cluster = clustered_workspace(Structure(), [ClusterSpec(1, uuid4())])
    return {**workspace, "clustering": cluster["clustering"]}


def store_workspaces(doc: ProjectDocument, *workspaces: dict[str, object]) -> None:
    """Store ``workspaces`` as the project's relaxation-analysis workspaces."""

    set_analysis_workspaces(doc, list(workspaces))


def pin_workspace(doc: ProjectDocument, workspace: dict[str, object]) -> None:
    """Store ``workspace`` and pin its clusters to the Muon Sites summary."""

    store_workspaces(doc, workspace)
    snapshot = build_muon_sites_summary_snapshot(workspace)
    assert snapshot is not None
    store_muon_sites_summary_snapshot(doc, str(snapshot["charge_state"]), snapshot)


def two_site_project(
    doc: ProjectDocument, host: Structure
) -> tuple[MuonSite, MuonSite, MuonSite, dict[str, object]]:
    """Three relaxed copies: ``low_a`` and ``low_b`` relax to one site, ``high`` to another.

    Returns the three sites and a stored workspace grouping ``low_a`` (8c, cluster 1)
    and ``high`` (4b, cluster 2); ``low_b`` is in no workspace.
    """

    low_a = add_relaxed_muon_site(doc, label="low_a", total_energy=-100.0)
    low_b = add_relaxed_muon_site(doc, label="low_b", total_energy=-99.999)
    high = add_relaxed_muon_site(doc, label="high", total_energy=-99.5)
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(2, relaxation_job_id(doc, high), (0.5, 0.0, 0.0), 0.5, "4b"),
            ClusterSpec(1, relaxation_job_id(doc, low_a), (0.25, 0.25, 0.25), 0.0, "8c"),
        ],
    )
    store_workspaces(doc, workspace)
    return low_a, low_b, high, workspace


def choose_page_sites(controller: object, keys: Sequence[object]) -> None:
    """Add ``keys`` to a relaxed-site page as ``Add sites…`` does, without the dialog.

    ``controller`` is a Hyperfine Coupling or Quantum Corrections controller; the
    Site catalogue's select mode is replaced for the call by one that returns
    ``keys``.
    """

    from unittest import mock

    from mufinder.app import muon_sites_dialog

    choice = muon_sites_dialog.SiteChoice(tuple(str(key) for key in keys))
    with mock.patch.object(muon_sites_dialog, "choose_sites", lambda *_a, **_k: choice):
        controller.add_sites()  # type: ignore[attr-defined]
