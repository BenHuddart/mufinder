"""Tests for durable Magnetic Fields calculation rows, status projection, and Schema 10 -> 11 parity."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    PROJECT_SCHEMA_VERSION,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    CalculationRun,
    Job,
    Result,
    StoppingSite,
    Structure,
)
from mufinder.persistence.codec import to_jsonable
from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.science.polarisation_simulation import PolarisationSettings
from mufinder.services.magnetic_field_calculation import run_prepared_magnetic_field_calculation
from mufinder.services.magnetic_field_results import (
    MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE,
    MAGNETIC_FIELD_PAGE_OWNER,
    MAGNETIC_FIELD_RESULT_TYPE,
    NUCLEAR_RELAXATION_RESULT_TYPE,
    attach_magnetic_field_results,
    magnetic_field_results,
    store_magnetic_field_results,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    add_manual_row,
    add_row_from_stopping_site,
    duplicate_row,
    list_magnetic_field_rows,
    magnetic_field_row_fingerprint,
    magnetic_field_row_owner,
    magnetic_field_row_result,
    magnetic_field_row_results,
    magnetic_field_row_status,
    magnetic_field_row_status_detail,
    prepare_magnetic_field_calculation_for_row,
    record_row_calculation_error,
    remove_rows,
    reorder_rows,
    row_has_relaxed_structure,
    row_relaxed_structure_id,
    store_row_dipolar_tensor_result,
    store_row_field_result,
    store_row_nuclear_relaxation_result,
    update_row,
)
from mufinder.services.magnetic_samples import create_sample, list_samples
from mufinder.services.magnetic_structures import (
    create_magnetic_structure,
    list_magnetic_structures,
)
from mufinder.services.polarisation_simulations import (
    SimulationSource,
    field_sources,
    polarisation_simulations,
    run_polarisation_simulation,
    stale_sources,
    store_polarisation_simulation,
)
from mufinder.services.project_service import ProjectService, UnsavedChanges
from tests.support.magnetic_fields import coo_structure, z_moment_component


def _make_relaxed_stopping_site(
    doc,
    host: Structure,
    *,
    name: str = "4a · site 1",
    origin_kind: str = STOPPING_SITE_CLUSTER_ORIGIN,
    with_relaxed_structure: bool = True,
) -> tuple[StoppingSite, Structure | None]:
    job = Job(
        label="mu_relax_1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job.id] = job
    relaxed_struct: Structure | None = None
    derived_ids = []
    if with_relaxed_structure:
        relaxed_struct = Structure(
            label="CoO_mu_relaxed",
            origin="muon_relaxation",
            lattice_vectors=copy.deepcopy(host.lattice_vectors),
            species=[*host.species, "H:mu"],
            fractional_positions=[*host.fractional_positions, [0.5, 0.0, 0.0]],
            parent_structure_id=host.id,
        )
        doc.structures[relaxed_struct.id] = relaxed_struct
        derived_ids.append(relaxed_struct.id)
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type="muon_relaxation",
        derived_structure_ids=derived_ids,
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    stop = StoppingSite(
        name=name,
        host_structure_id=host.id,
        fractional_position=[0.5, 0.0, 0.0],
        origin_kind=origin_kind,
        representative_job_id=job.id,
        source_key=f"site:{job.id}",
    )
    doc.stopping_sites[stop.id] = stop
    return stop, relaxed_struct


def test_strict_relaxed_structure_invariant_across_cluster_single_uep_and_manual(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "invariant.mufinder", "Invariant")
    host = coo_structure()
    service.add_structure(doc, host)

    cluster_site, cluster_struct = _make_relaxed_stopping_site(
        doc, host, name="Cluster 1", origin_kind=STOPPING_SITE_CLUSTER_ORIGIN
    )
    single_site, single_struct = _make_relaxed_stopping_site(
        doc, host, name="Single 1", origin_kind=STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
    )
    uep_site = StoppingSite(
        name="UEP site 1",
        charge_state="",
        host_structure_id=host.id,
        fractional_position=[0.0, 0.5, 0.5],
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        representative_job_id=cluster_site.representative_job_id,
        source_key="uep:job:0",
    )
    doc.stopping_sites[uep_site.id] = uep_site

    row_cluster = add_row_from_stopping_site(doc, cluster_site.id, include_distortion=True)
    assert row_has_relaxed_structure(doc, row_cluster) is True
    assert row_relaxed_structure_id(doc, row_cluster) == cluster_struct.id
    assert row_cluster.include_distortion is True

    row_single = add_row_from_stopping_site(doc, single_site.id, include_distortion=True)
    assert row_has_relaxed_structure(doc, row_single) is True
    assert row_relaxed_structure_id(doc, row_single) == single_struct.id

    # UEP site MUST report relaxed_structure == False and refuse include_distortion=True.
    row_uep = add_row_from_stopping_site(doc, uep_site.id)
    assert row_has_relaxed_structure(doc, row_uep) is False
    assert row_uep.include_distortion is False
    with pytest.raises(ValueError, match="requires a relaxed structure"):
        add_row_from_stopping_site(doc, uep_site.id, include_distortion=True)
    with pytest.raises(ValueError, match="requires a relaxed structure"):
        update_row(doc, row_uep.id, include_distortion=True)

    # Manual site MUST report relaxed_structure == False and refuse include_distortion=True.
    row_manual = add_manual_row(doc, (0.5, 0.0, 0.0), label="Manual 1")
    assert row_has_relaxed_structure(doc, row_manual) is False
    assert row_manual.include_distortion is False
    with pytest.raises(ValueError, match="not available for manual"):
        add_manual_row(doc, (0.5, 0.0, 0.0), include_distortion=True)
    with pytest.raises(ValueError, match="requires a relaxed structure"):
        update_row(doc, row_manual.id, include_distortion=True)

    # Switching a distortion-enabled relaxed row to UEP or manual clamps include_distortion=False.
    update_row(doc, row_cluster.id, stopping_site_id=uep_site.id)
    assert row_cluster.include_distortion is False
    assert row_has_relaxed_structure(doc, row_cluster) is False

    # If a relaxed Structure is deleted while include_distortion=True, row projects stale.
    del doc.structures[single_struct.id]
    assert row_has_relaxed_structure(doc, row_single) is False
    assert magnetic_field_row_status(doc, row_single) == MagneticFieldRowStatus.STALE


def test_row_crud_repeated_sites_reordering_and_result_cleanup(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "crud.mufinder", "Crud")
    host = coo_structure()
    service.add_structure(doc, host)
    stop, _ = _make_relaxed_stopping_site(doc, host, name="4a · site 1")
    mag = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )

    r1 = add_row_from_stopping_site(doc, stop.id, magnetic_structure_id=mag.id)
    r2 = add_row_from_stopping_site(doc, stop.id, magnetic_structure_id=mag.id)
    assert r1.label == "4a · site 1"
    assert r2.label == "4a · site 1 2"
    assert [row.id for row in list_magnetic_field_rows(doc)] == [r1.id, r2.id]

    store_row_field_result(
        doc, r1.id, kind="commensurate", results=[{"site_label": "4a", "total_T": [0.0, 0.0, 0.1]}]
    )
    store_row_dipolar_tensor_result(doc, r1.id, results=[{"site_label": "4a"}])
    store_row_nuclear_relaxation_result(doc, r1.id, result={"sigma_us_inv": 0.25})
    assert len(magnetic_field_row_results(doc, r1.id)) == 3

    dup = duplicate_row(doc, r1.id)
    assert dup.label == "4a · site 1 copy"
    assert dup.calculated_fingerprint is None
    assert magnetic_field_row_results(doc, dup.id) == []

    reorder_rows(doc, [dup.id, r2.id, r1.id])
    assert [row.id for row in list_magnetic_field_rows(doc)] == [dup.id, r2.id, r1.id]

    # Removing r1 cleans up its owned Result records cleanly.
    remove_rows(doc, [r1.id])
    assert r1.id not in doc.magnetic_field_rows
    assert magnetic_field_row_results(doc, r1.id) == []
    assert [row.position for row in list_magnetic_field_rows(doc)] == [0, 1]


def test_row_status_projection_covers_all_six_states(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "states.mufinder", "States")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))

    # 1. Incomplete: missing magnetic structure.
    row = add_manual_row(doc, (0.5, 0.0, 0.0), label="Site A")
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.INCOMPLETE

    # 2. Incomplete: manual site closer than 0.5 Å to Co at (0, 0, 0).
    too_close = add_manual_row(
        doc, (0.05, 0.0, 0.0), label="Too close", magnetic_structure_id=mag.id
    )
    info_close = magnetic_field_row_status_detail(doc, too_close)
    assert info_close.status == MagneticFieldRowStatus.INCOMPLETE
    assert "0.5" in info_close.reason

    # 3. Ready: valid structure and clear position.
    update_row(doc, row.id, magnetic_structure_id=mag.id)
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.READY

    # 4. Failed: error recorded; editing inputs clears error back to ready.
    record_row_calculation_error(doc, row.id, "Backend failed")
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.FAILED
    update_row(doc, row.id, sample_id=sample.id)
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.READY

    # 5. Completed: store field result stamps fingerprint.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Site A", "total_T": [0.0, 0.0, 0.12]}],
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED
    fp_before = magnetic_field_row_fingerprint(doc, row)

    # 6. Edited: changing dipolar parameter changes fingerprint.
    update_row(doc, row.id, contact_coupling=0.5, contact_coupling_unit="T_per_muB")
    assert magnetic_field_row_fingerprint(doc, row) != fp_before
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED

    # 7. Stale: stopping site marked stale.
    stop, _ = _make_relaxed_stopping_site(doc, host, name="Stale site")
    stale_row = add_row_from_stopping_site(doc, stop.id, magnetic_structure_id=mag.id)
    assert magnetic_field_row_status(doc, stale_row) == MagneticFieldRowStatus.READY
    stop.stale_reason = "Its analysis was deleted."
    assert magnetic_field_row_status(doc, stale_row) == MagneticFieldRowStatus.STALE


def test_prepare_and_run_calculation_directly_from_row(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "calc.mufinder", "Calc")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Midpoint",
        magnetic_structure_id=mag.id,
        sample_id=sample.id,
        include_equivalent_sites=False,
    )

    request = prepare_magnetic_field_calculation_for_row(doc, row.id)
    outcome = run_prepared_magnetic_field_calculation(request)
    record = store_row_field_result(doc, row.id, kind=outcome.kind, results=outcome.results)

    assert record.data["owner"] == magnetic_field_row_owner(row.id)
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED


def test_schema_10_project_migrates_losslessly_and_survives_save_reload_with_polarisation(
    tmp_path: Path,
) -> None:
    """Full end-to-end Schema 10 -> 11 parity test through ProjectService."""

    from mufinder.services.stopping_sites import reconcile_stopping_sites
    from tests.support.muon_sites import (
        ClusterSpec,
        add_relaxed_muon_site,
        clustered_workspace,
        relaxation_job_id,
        store_workspaces,
    )
    from tests.support.uep_results import store_grouped_uep_search

    root = tmp_path / "schema10_parity.mufinder"
    service = ProjectService()
    doc = service.create_project(root, "Schema10Parity")
    host = coo_structure()
    service.add_structure(doc, host)

    # Real live structural-relaxation cluster stopping site + real live UEP batch-search stopping site.
    muon_site = add_relaxed_muon_site(doc, label="Site 1")
    relaxed_job_id = relaxation_job_id(doc, muon_site)
    relax_run = doc.runs[muon_site.relaxation_run_id]
    relaxed_struct_id = doc.results[relax_run.result_id].derived_structure_ids[0]
    relaxed_struct = doc.structures[relaxed_struct_id]
    ws_analysis = clustered_workspace(
        host,
        [ClusterSpec(1, relaxed_job_id, (0.5, 0.0, 0.0), 0.0)],
        name="Positive muon analysis",
    )
    store_workspaces(doc, ws_analysis)
    uep_job = store_grouped_uep_search(doc, host, minima=[((0.0, 0.5, 0.5), -1.2, 1)])
    uep_job_id = uep_job.id
    reconcile_stopping_sites(doc)
    relaxed_stop = next(
        s for s in doc.stopping_sites.values() if s.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
    )
    uep_stop = next(
        s for s in doc.stopping_sites.values() if s.origin_kind == STOPPING_SITE_UEP_ORIGIN
    )
    assert relaxed_stop.representative_job_id == relaxed_job_id
    assert not relaxed_stop.stale_reason
    assert not uep_stop.stale_reason

    model_a = MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)).to_json()
    model_b = MagneticStructureModel(components=(z_moment_component("c2", "Co3", 2),)).to_json()
    doc.project.magnetic_structure = copy.deepcopy(model_a)
    host.properties["magnetic_structure"] = copy.deepcopy(model_a)

    plate_sample = DemagnetizingSample(shape="infinite_plate", plate_normal_axis="c").to_json()
    ellipsoid_sample = DemagnetizingSample(shape="ellipsoid", semi_axes=(3.0, 2.0, 1.0)).to_json()

    page_form = {
        "demag_shape": "infinite_plate",
        "demag_sample": copy.deepcopy(plate_sample),
        "include_equivalent_sites": True,
        "hyperfine_coupling": "0.2",
        "hyperfine_coupling_unit": "angstrom^-3",
        "selected_muon_site": {
            "source": "relaxation_clustering",
            "label": "Relaxed cluster 1",
            "fractional_position": [0.5, 0.0, 0.0],
            "distortion_structure_id": str(relaxed_struct.id),
            "include_distortion": True,
            "properties": {
                "cluster": {"representative_job_id": str(relaxed_stop.representative_job_id)}
            },
        },
        "magnetic_field_results": {
            "kind": "commensurate",
            "site_source": "relaxation_clustering",
            "calculation_version": 1,
            "host_moment_method_version": 2,
            "sphere_method_version": 2,
            "results": [
                {
                    "site_label": "4a · site 1",
                    "muon_position": [0.5, 0.0, 0.0],
                    "dipolar_T": [0.0, 0.0, 0.15],
                    "lorentz_T": [0.0, 0.0, 0.05],
                    "contact_T": [0.0, 0.0, 0.0],
                    "demag_T": [0.0, 0.0, -0.02],
                    "total_T": [0.0, 0.0, 0.18],
                    "magnitude_T": 0.18,
                }
            ],
        },
        "dipolar_tensor_results": [{"site_label": "4a · site 1"}],
        "nuclear_relaxation_results": {"mode": "zero_field_powder", "sigma_us_inv": 0.31},
    }
    doc.ui_state["magnetic_field_form"] = store_magnetic_field_results(
        doc, MAGNETIC_FIELD_PAGE_OWNER, page_form
    )

    ws_uep_form = {
        "demag_shape": "infinite_plate",
        "demag_sample": copy.deepcopy(plate_sample),
        "selected_muon_site": {
            "source": "uep_clustering",
            "label": "UEP site 1",
            "fractional_position": [0.0, 0.5, 0.5],
            "distortion_structure_id": str(relaxed_struct.id),
            "include_distortion": True,
            "properties": {
                "source_job_id": str(uep_job_id),
                "cluster": {"representative_index": 0},
            },
        },
        "magnetic_field_results": {
            "kind": "commensurate",
            "site_source": "uep_clustering",
            "calculation_version": 1,
            "host_moment_method_version": 2,
            "sphere_method_version": 2,
            "results": [
                {
                    "site_label": "UEP site 1",
                    "muon_position": [0.0, 0.5, 0.5],
                    "dipolar_T": [0.0, 0.0, 0.09],
                    "lorentz_T": [0.0, 0.0, 0.02],
                    "contact_T": [0.0, 0.0, 0.0],
                    "demag_T": [0.0, 0.0, -0.01],
                    "total_T": [0.0, 0.0, 0.10],
                    "magnitude_T": 0.10,
                }
            ],
        },
    }
    ws_manual_form = {
        "demag_shape": "ellipsoid",
        "demag_sample": copy.deepcopy(ellipsoid_sample),
        "selected_muon_site": {
            "source": "custom",
            "label": "Custom probe",
            "fractional_position": [0.5, 0.5, 0.0],
            "include_distortion": True,
        },
    }
    doc.ui_state["magnetic_field_workspaces"] = [
        {
            "id": "ws-uep",
            "title": "UEP estimate",
            "magnetic_structure": copy.deepcopy(model_a),
            "form": store_magnetic_field_results(doc, "ws-uep", ws_uep_form),
        },
        {
            "id": "ws-manual",
            "title": "Ellipsoid manual",
            "magnetic_structure": copy.deepcopy(model_b),
            "form": ws_manual_form,
        },
    ]

    # Create a Polarisation simulation referencing BOTH legacy page and ws-uep.
    sim_record = run_polarisation_simulation(
        doc,
        title="Combined sim",
        settings=PolarisationSettings(end_time_us=2.0, time_points=32),
        sources=[
            SimulationSource(owner=MAGNETIC_FIELD_PAGE_OWNER, record_id="", title="", weight=0.7),
            SimulationSource(owner="ws-uep", record_id="", title="", weight=0.3),
        ],
    )
    store_polarisation_simulation(doc, sim_record)
    assert stale_sources(doc, sim_record) == []

    # Persist as Schema 10 on disk.
    doc.project.schema_version = 10
    service.save_project(doc)
    manifest_path = root / "project.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_manifest["schema_version"] = 10
    manifest_path.write_text(json.dumps(raw_manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Load -> triggers Schema 10 -> 11 migration + post-load finalization.
    loader = ProjectService()
    loaded = loader.load_project(root)

    assert loaded.project.schema_version == PROJECT_SCHEMA_VERSION == 11
    assert loader.unsaved_changes(loaded) == UnsavedChanges.TIDYING
    assert (
        len(list_magnetic_structures(loaded)) == 2
    )  # model_a deduplicated across manifest/host/ws-uep
    assert len(list_samples(loaded)) == 2  # plate deduplicated across page/ws-uep + ellipsoid
    rows = list_magnetic_field_rows(loaded)
    assert len(rows) == 3
    by_legacy = {row.legacy_owner: row for row in rows}

    page_row = by_legacy[MAGNETIC_FIELD_PAGE_OWNER]
    uep_row = by_legacy["ws-uep"]
    manual_row = by_legacy["ws-manual"]

    assert page_row.stopping_site_id == relaxed_stop.id
    assert row_has_relaxed_structure(loaded, page_row) is True
    assert page_row.include_distortion is True
    assert magnetic_field_row_status(loaded, page_row) == MagneticFieldRowStatus.COMPLETED

    assert uep_row.stopping_site_id == uep_stop.id
    assert row_has_relaxed_structure(loaded, uep_row) is False
    assert uep_row.include_distortion is False
    assert magnetic_field_row_status(loaded, uep_row) == MagneticFieldRowStatus.COMPLETED

    assert manual_row.stopping_site_id is None
    assert manual_row.manual_fractional_position == (0.5, 0.5, 0.0)
    assert row_has_relaxed_structure(loaded, manual_row) is False
    assert manual_row.include_distortion is False
    assert magnetic_field_row_status(loaded, manual_row) == MagneticFieldRowStatus.READY

    # All field/tensor/nuclear results preserved and accessible via BOTH row owner and legacy owner!
    assert magnetic_field_row_result(loaded, page_row.id, MAGNETIC_FIELD_RESULT_TYPE) is not None
    assert (
        magnetic_field_row_result(loaded, page_row.id, MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE)
        is not None
    )
    assert (
        magnetic_field_row_result(loaded, page_row.id, NUCLEAR_RELAXATION_RESULT_TYPE) is not None
    )
    assert len(magnetic_field_results(loaded, MAGNETIC_FIELD_PAGE_OWNER)) == 3
    attached = attach_magnetic_field_results(
        loaded, MAGNETIC_FIELD_PAGE_OWNER, loaded.ui_state["magnetic_field_form"]
    )
    assert attached["nuclear_relaxation_results"]["sigma_us_inv"] == pytest.approx(0.31)

    # Polarisation simulation survives non-stale and field_sources has zero duplicates!
    loaded_sims = polarisation_simulations(loaded)
    assert len(loaded_sims) == 1
    assert stale_sources(loaded, loaded_sims[0]) == []
    assert [s.owner for s in loaded_sims[0].sources] == [
        magnetic_field_row_owner(page_row.id),
        magnetic_field_row_owner(uep_row.id),
    ]
    sources_listed = field_sources(loaded)
    assert {s.owner for s in sources_listed} == {
        magnetic_field_row_owner(page_row.id),
        magnetic_field_row_owner(uep_row.id),
    }

    # Save -> Reload bit-clean parity.
    loader.save_project(loaded)
    reloader = ProjectService()
    reloaded = reloader.load_project(root)

    assert reloaded.project.schema_version == 11
    assert reloader.validate_document(reloaded) == []
    assert to_jsonable(reloaded.magnetic_structures) == to_jsonable(loaded.magnetic_structures)
    assert to_jsonable(reloaded.magnetic_samples) == to_jsonable(loaded.magnetic_samples)
    assert to_jsonable(reloaded.magnetic_field_rows) == to_jsonable(loaded.magnetic_field_rows)
    assert not reloaded.pending_migration_save
    assert stale_sources(reloaded, polarisation_simulations(reloaded)[0]) == []
    for row in list_magnetic_field_rows(reloaded):
        assert magnetic_field_row_status(reloaded, row) == magnetic_field_row_status(
            loaded, loaded.magnetic_field_rows[row.id]
        )
