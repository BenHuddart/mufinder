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


def _fm_model() -> MagneticStructureModel:
    return MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),))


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


def test_prepare_and_run_calculation_directly_from_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.science.magnetic_fields import MagneticFieldResult
    from mufinder.services import magnetic_field_calculation as calc_module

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

    stub_result = MagneticFieldResult(
        site_label="Midpoint",
        muon_position=(0.5, 0.0, 0.0),
        dipolar=(0.0, 0.0, 0.15),
        lorentz=(0.0, 0.0, 0.05),
        contact=(0.0, 0.0, 0.0),
        demag=(0.0, 0.0, -0.05),
        applied=(0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(
        calc_module,
        "calculate_commensurate_fields",
        lambda *_args, **_kwargs: [stub_result],
    )

    request = prepare_magnetic_field_calculation_for_row(doc, row.id)
    assert request.input_fingerprint == magnetic_field_row_fingerprint(doc, row)
    outcome = run_prepared_magnetic_field_calculation(request)
    record = store_row_field_result(
        doc,
        row.id,
        kind=outcome.kind,
        results=outcome.results,
        calculated_fingerprint=request.input_fingerprint,
    )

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
        settings=PolarisationSettings(end_time_us=2.0),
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
    assert "magnetic_field_form" not in loaded.ui_state
    assert "magnetic_field_workspaces" not in loaded.ui_state
    attached = attach_magnetic_field_results(loaded, MAGNETIC_FIELD_PAGE_OWNER, {})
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


def test_uep_migration_matches_by_position_when_repeat_search_reuses_index_zero(
    tmp_path: Path,
) -> None:
    from mufinder.domain.models import STOPPING_SITE_UEP_ORIGIN, StoppingSite
    from mufinder.services.magnetic_field_results import UEP_SITE_SOURCE
    from tests.support.uep_results import store_grouped_uep_search

    root = tmp_path / "uep_reused_index.mufinder"
    service = ProjectService()
    doc = service.create_project(root, "UepReusedIndex")
    host = coo_structure()
    service.add_structure(doc, host)

    # Repeat UEP search reuses representative_index 0 for a NEW minimum at (0.1, 0.1, 0.1).
    uep_job = store_grouped_uep_search(doc, host, minima=[((0.1, 0.1, 0.1), -1.5, 1)])
    # Stale earlier UEP StoppingSite at (0.5, 0.5, 0.5) also carried source_key uep:<job_id>:0.
    stale_old = StoppingSite(
        name="Old UEP site 1",
        host_structure_id=host.id,
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        representative_job_id=uep_job.id,
        source_key=f"uep:{uep_job.id}:0",
        fractional_position=[0.5, 0.5, 0.5],
        stale_reason="Its UEP search was replaced.",
    )
    doc.stopping_sites[stale_old.id] = stale_old

    doc.ui_state["magnetic_field_workspaces"] = [
        {
            "id": "ws-old-uep",
            "title": "Old UEP selection",
            "form": {
                "selected_muon_site": {
                    "source": UEP_SITE_SOURCE,
                    "label": "Old UEP site 1",
                    "fractional_position": [0.5, 0.5, 0.5],
                    "properties": {
                        "source_job_id": str(uep_job.id),
                        "cluster": {"cluster_index": 1, "representative_index": 0},
                    },
                }
            },
        }
    ]

    doc.project.schema_version = 10
    service.save_project(doc)
    manifest_path = root / "project.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_manifest["schema_version"] = 10
    manifest_path.write_text(json.dumps(raw_manifest, indent=2, sort_keys=True), encoding="utf-8")

    loaded = ProjectService().load_project(root)
    row = next(r for r in list_magnetic_field_rows(loaded) if r.legacy_owner == "ws-old-uep")
    # Must bind to the position-matched stale UEP record at (0.5, 0.5, 0.5), NOT the live index-0 site.
    assert row.stopping_site_id == stale_old.id
    assert loaded.stopping_sites[row.stopping_site_id].fractional_position == pytest.approx(
        [0.5, 0.5, 0.5]
    )


def test_finalize_converts_each_legacy_spin_record_from_its_own_moments_and_preserves_hostless(
    tmp_path: Path,
) -> None:
    from mufinder.domain.models import SavedMagneticStructure
    from mufinder.services.magnetic_field_rows import finalize_migrated_magnetic_field_entities
    from mufinder.services.magnetic_structures import magnetic_structure_model

    service = ProjectService()
    doc = service.create_project(tmp_path / "raw_spins.mufinder", "RawSpins")
    host = coo_structure()
    host.properties["magnetic_structure"] = {
        "moments": [{"atom_index": 0, "label": "Co1", "vector": [0.0, 0.0, 9.0]}]
    }
    service.add_structure(doc, host)

    raw_a = SavedMagneticStructure(
        name="Spin A",
        host_structure_id=host.id,
        model={"moments": [{"atom_index": 0, "label": "Co1", "vector": [0.0, 0.0, 1.5]}]},
    )
    raw_b = SavedMagneticStructure(
        name="Spin B",
        host_structure_id=host.id,
        model={"moments": [{"atom_index": 0, "label": "Co1", "vector": [0.0, 0.0, 3.25]}]},
    )
    orphan_a = SavedMagneticStructure(
        name="Orphan A",
        host_structure_id=None,
        model={"moments": [{"atom_index": 0, "label": "Co1", "vector": [0.0, 0.0, 1.0]}]},
    )
    orphan_b = SavedMagneticStructure(
        name="Orphan B",
        host_structure_id=None,
        model={"moments": [{"atom_index": 0, "label": "Co1", "vector": [0.0, 0.0, 2.0]}]},
    )
    for item in (raw_a, raw_b, orphan_a, orphan_b):
        doc.magnetic_structures[item.id] = item

    finalize_migrated_magnetic_field_entities(doc)

    # Distinct raw records convert from their OWN moments (not host's 9.0) and never merge.
    assert raw_a.id in doc.magnetic_structures
    assert raw_b.id in doc.magnetic_structures
    mz_a = magnetic_structure_model(raw_a).components[0].terms[0].coefficient.real[2]
    mz_b = magnetic_structure_model(raw_b).components[0].terms[0].coefficient.real[2]
    assert mz_a == pytest.approx(1.5)
    assert mz_b == pytest.approx(3.25)

    # Hostless raw records are preserved untouched rather than wiped to empty and merged.
    assert orphan_a.id in doc.magnetic_structures
    assert orphan_b.id in doc.magnetic_structures
    assert orphan_a.model["moments"][0]["vector"] == [0.0, 0.0, 1.0]
    assert orphan_b.model["moments"][0]["vector"] == [0.0, 0.0, 2.0]


def test_fingerprint_tracks_in_place_host_and_distorted_geometry_changes(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "geom_fp.mufinder", "GeomFp")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
    stop, distorted = _make_relaxed_stopping_site(doc, host)
    row = add_row_from_stopping_site(
        doc,
        stop.id,
        magnetic_structure_id=mag.id,
        include_distortion=True,
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[{"site_label": "4a", "total_T": [0.0, 0.0, 0.2]}]
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    # In-place continuation update to distorted structure geometry (same UUID!) flips -> edited.
    distorted.fractional_positions[0] = [0.02, 0.0, 0.0]
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED

    # Re-stamp, then mutate host lattice in place -> flips -> edited.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "4a", "total_T": [0.0, 0.0, 0.21]}],
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED
    host.lattice_vectors[0] = [4.30, 0.0, 0.0]
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED


def test_prepared_fingerprint_detects_concurrent_edit_before_worker_commits(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "concurrent.mufinder", "Concurrent")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
    row = add_manual_row(doc, (0.5, 0.0, 0.0), label="Site", magnetic_structure_id=mag.id)

    request = prepare_magnetic_field_calculation_for_row(doc, row.id)
    assert request.input_fingerprint is not None

    # User edits the row while the background worker is still calculating.
    update_row(doc, row.id, contact_coupling=0.8, contact_coupling_unit="T_per_muB")

    # Worker finishes and commits the fingerprint captured at prepare time -> EDITED, not COMPLETED.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Site", "total_T": [0.0, 0.0, 0.2]}],
        calculated_fingerprint=request.input_fingerprint,
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED


def test_legacy_recalculation_invalidates_row_fingerprint_and_preserves_journal_route(
    tmp_path: Path,
) -> None:
    from mufinder.domain.models import MagneticFieldRow
    from mufinder.services.journal import build_journal

    service = ProjectService()
    doc = service.create_project(tmp_path / "legacy_bridge.mufinder", "LegacyBridge")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())

    page_row = MagneticFieldRow(
        label="Page row",
        host_structure_id=host.id,
        manual_fractional_position=(0.5, 0.0, 0.0),
        magnetic_structure_id=mag.id,
        legacy_owner=MAGNETIC_FIELD_PAGE_OWNER,
    )
    ws_row = MagneticFieldRow(
        label="WS row",
        host_structure_id=host.id,
        manual_fractional_position=(0.25, 0.25, 0.25),
        magnetic_structure_id=mag.id,
        legacy_owner="ws-1",
    )
    doc.magnetic_field_rows[page_row.id] = page_row
    doc.magnetic_field_rows[ws_row.id] = ws_row

    initial_entry = {
        "site_label": "Site A",
        "muon_position": [0.5, 0.0, 0.0],
        "total_T": [0.0, 0.0, 0.2],
        "magnitude_T": 0.2,
    }
    store_row_field_result(doc, page_row.id, kind="commensurate", results=[initial_entry])
    assert magnetic_field_row_status(doc, page_row) == MagneticFieldRowStatus.COMPLETED

    # Re-saving identical results via legacy bridge keeps the COMPLETED stamp intact.
    same_form = attach_magnetic_field_results(doc, MAGNETIC_FIELD_PAGE_OWNER, {})
    store_magnetic_field_results(doc, MAGNETIC_FIELD_PAGE_OWNER, same_form)
    assert magnetic_field_row_status(doc, page_row) == MagneticFieldRowStatus.COMPLETED

    # Legacy recalculation with different site/values invalidates fingerprint -> EDITED, and
    # writes journal finding with legacy owner (main page route, NOT magnetic_field_row:<id>).
    new_entry = {
        "site_label": "Site B",
        "muon_position": [0.25, 0.25, 0.25],
        "total_T": [0.0, 0.0, 0.35],
        "magnitude_T": 0.35,
    }
    store_magnetic_field_results(
        doc,
        MAGNETIC_FIELD_PAGE_OWNER,
        {"magnetic_field_results": {"kind": "commensurate", "results": [new_entry]}},
        journal_title="Magnetic Fields",
    )
    assert page_row.calculated_fingerprint is None
    assert magnetic_field_row_status(doc, page_row) == MagneticFieldRowStatus.EDITED

    store_magnetic_field_results(
        doc,
        "ws-1",
        {"magnetic_field_results": {"kind": "commensurate", "results": [new_entry]}},
        journal_title="Helix WS",
    )
    journal_entries = [
        entry for day in build_journal("LegacyBridge", doc.provenance).days for entry in day.entries
    ]
    mf_findings = [
        e
        for e in journal_entries
        if "Magnetic field calculated" in e.title and e.route == MAGNETIC_FIELD_PAGE_OWNER
    ]
    assert len(mf_findings) == 2
    assert all(e.open_label == "Open in Magnetic Fields" for e in mf_findings)


def test_measured_magnetization_requires_vector_in_crud_status_and_options(tmp_path: Path) -> None:
    from mufinder.domain.models import MagneticFieldRow
    from mufinder.science.magnetic_fields import MagneticFieldError
    from mufinder.services.magnetic_field_rows import row_field_options

    service = ProjectService()
    doc = service.create_project(tmp_path / "meas_vec.mufinder", "MeasVec")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
    stop, _ = _make_relaxed_stopping_site(doc, host)

    with pytest.raises(ValueError, match="measured magnetization vector"):
        add_manual_row(
            doc,
            (0.5, 0.0, 0.0),
            magnetic_structure_id=mag.id,
            use_measured_magnetization=True,
            measured_magnetization=None,
        )
    with pytest.raises(ValueError, match="measured magnetization vector"):
        add_row_from_stopping_site(
            doc,
            stop.id,
            magnetic_structure_id=mag.id,
            use_measured_magnetization=True,
            measured_magnetization=None,
        )

    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        magnetic_structure_id=mag.id,
        use_measured_magnetization=True,
        measured_magnetization=(0.0, 0.0, 1.5),
    )
    with pytest.raises(ValueError, match="measured magnetization vector"):
        update_row(doc, row.id, measured_magnetization=None)

    # A row loaded from disk with use_measured_magnetization=True and no vector projects INCOMPLETE.
    corrupt_row = MagneticFieldRow(
        label="Disk row",
        host_structure_id=host.id,
        manual_fractional_position=(0.5, 0.0, 0.0),
        magnetic_structure_id=mag.id,
        use_measured_magnetization=True,
        measured_magnetization=None,
    )
    doc.magnetic_field_rows[corrupt_row.id] = corrupt_row
    assert magnetic_field_row_status(doc, corrupt_row) == MagneticFieldRowStatus.INCOMPLETE
    with pytest.raises(MagneticFieldError, match="without a magnetization vector"):
        row_field_options(doc, corrupt_row)


def test_finalization_isolates_malformed_entries_and_fatal_error_does_not_commit_schema_11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.services import magnetic_field_rows as rows_mod

    # 1. Malformed model (schema_version: null) must not abort finalization of valid rows.
    root = tmp_path / "malformed_entry.mufinder"
    service = ProjectService()
    doc = service.create_project(root, "MalformedEntry")
    host = coo_structure()
    service.add_structure(doc, host)
    doc.project.magnetic_structure = _fm_model().to_json()
    doc.ui_state["magnetic_field_form"] = store_magnetic_field_results(
        doc,
        MAGNETIC_FIELD_PAGE_OWNER,
        {
            "demag_shape": "sphere",
            "selected_muon_site": {
                "source": "custom",
                "label": "Valid page",
                "fractional_position": [0.5, 0.0, 0.0],
            },
            "magnetic_field_results": {
                "kind": "commensurate",
                "results": [{"site_label": "Valid page", "total_T": [0.0, 0.0, 0.2]}],
            },
        },
    )
    doc.ui_state["magnetic_field_workspaces"] = [
        {
            "id": "ws-bad-model",
            "title": "Bad schema version",
            "magnetic_structure": {
                "schema_version": None,
                "components": [{"component_id": "bad"}],
            },
            "form": {
                "selected_muon_site": {
                    "source": "custom",
                    "label": "Bad WS",
                    "fractional_position": [0.25, 0.25, 0.25],
                }
            },
        }
    ]
    doc.project.schema_version = 10
    service.save_project(doc)
    manifest_path = root / "project.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["schema_version"] = 10
    manifest_path.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")

    loaded = ProjectService().load_project(root)
    assert loaded.project.schema_version == 11
    page_row = next(
        r for r in list_magnetic_field_rows(loaded) if r.legacy_owner == MAGNETIC_FIELD_PAGE_OWNER
    )
    assert page_row.calculated_fingerprint is not None
    assert magnetic_field_row_status(loaded, page_row) == MagneticFieldRowStatus.COMPLETED

    # 2. Unexpected fatal exception in finalizer must NOT commit schema_version = 11 AND
    #    must still require atomic migration journaling for already-migrated rows/results.
    def _boom(_doc):
        raise RuntimeError("unexpected finalizer failure")

    monkeypatch.setattr(rows_mod, "finalize_migrated_magnetic_field_entities", _boom)
    loader = ProjectService()
    failed_doc = loader.load_project(root)
    assert failed_doc.project.schema_version == 10
    assert failed_doc.pending_migration_save is True
    assert any("schema 11" in warning for warning in failed_doc.integrity_warnings)

    journal_calls: list[bool] = []
    orig_migrated_save = ProjectService._save_migrated_project

    def _spy_migrated_save(self, document, store, root_key):
        journal_calls.append(True)
        return orig_migrated_save(self, document, store, root_key)

    monkeypatch.setattr(ProjectService, "_save_migrated_project", _spy_migrated_save)
    loader.save_project(failed_doc)
    assert journal_calls == [True]
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["schema_version"] == 10


def test_legacy_result_writes_and_removals_are_scoped_to_active_host(tmp_path: Path) -> None:
    from mufinder.domain.models import MagneticFieldRow
    from mufinder.services.magnetic_field_results import remove_magnetic_field_results
    from tests.support.structures import silicon_oxide_host

    service = ProjectService()
    doc = service.create_project(tmp_path / "host_scope.mufinder", "HostScope")
    host_a = coo_structure()
    host_b = silicon_oxide_host()
    service.add_structure(doc, host_a)
    service.add_structure(doc, host_b)
    doc.project.host_structure_id = host_a.id

    mag_a = create_magnetic_structure(
        doc, name="FM A", host_structure_id=host_a.id, model=_fm_model()
    )
    row_a = MagneticFieldRow(
        label="Host A page",
        host_structure_id=host_a.id,
        manual_fractional_position=(0.5, 0.0, 0.0),
        magnetic_structure_id=mag_a.id,
        legacy_owner=MAGNETIC_FIELD_PAGE_OWNER,
    )
    doc.magnetic_field_rows[row_a.id] = row_a
    orig_rec = store_row_field_result(
        doc,
        row_a.id,
        kind="commensurate",
        results=[{"site_label": "Host A", "total_T": [0.0, 0.0, 0.2]}],
    )

    # Switch to host B: legacy "magnetic_fields" writes and removals must NOT touch host A's row!
    doc.project.host_structure_id = host_b.id
    store_magnetic_field_results(
        doc,
        MAGNETIC_FIELD_PAGE_OWNER,
        {
            "magnetic_field_results": {
                "kind": "commensurate",
                "results": [{"site_label": "Host B", "total_T": [0.0, 0.0, 0.9]}],
            }
        },
    )
    assert magnetic_field_row_result(doc, row_a.id, MAGNETIC_FIELD_RESULT_TYPE).id == orig_rec.id
    assert magnetic_field_row_status(doc, row_a) == MagneticFieldRowStatus.COMPLETED

    remove_magnetic_field_results(doc, MAGNETIC_FIELD_PAGE_OWNER)
    assert magnetic_field_row_result(doc, row_a.id, MAGNETIC_FIELD_RESULT_TYPE).id == orig_rec.id
    assert magnetic_field_row_status(doc, row_a) == MagneticFieldRowStatus.COMPLETED

    # Explicit canonical row owner remains addressable regardless of active host.
    remove_magnetic_field_results(doc, magnetic_field_row_owner(row_a.id))
    assert magnetic_field_row_result(doc, row_a.id, MAGNETIC_FIELD_RESULT_TYPE) is None


def test_uep_asymmetric_match_preserves_saved_position_and_distortion_mismatch_stays_edited(
    tmp_path: Path,
) -> None:
    from uuid import uuid4

    from mufinder.domain.models import STOPPING_SITE_UEP_ORIGIN, StoppingSite
    from mufinder.services.magnetic_field_results import UEP_SITE_SOURCE
    from mufinder.services.magnetic_field_rows import finalize_migrated_magnetic_field_entities
    from mufinder.services.magnetic_structures import magnetic_structure_model

    service = ProjectService()
    doc = service.create_project(tmp_path / "uep_asym_dist.mufinder", "UepAsymDist")
    host = coo_structure()
    host.properties["atomic_spins"] = [2.5, 0.0, 0.0, 0.0]
    service.add_structure(doc, host)

    # 1. UEP StoppingSite whose primary position is (0.25, 0.25, 0.25) but whose asymmetric
    #    representative is (0.75, 0.75, 0.75): legacy calculation at (0.75, 0.75, 0.75) MUST
    #    preserve (0.75, 0.75, 0.75) rather than switching coordinates to (0.25, 0.25, 0.25)!
    uep_job_id = uuid4()
    uep_stop = StoppingSite(
        name="UEP site 1",
        host_structure_id=host.id,
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        representative_job_id=uep_job_id,
        source_key=f"uep:{uep_job_id}:0",
        fractional_position=[0.25, 0.25, 0.25],
        grouping={"asymmetric_fractional_position": [0.75, 0.75, 0.75]},
    )
    doc.stopping_sites[uep_stop.id] = uep_stop

    # 2. Relaxed StoppingSite whose legacy distortion_structure_id differs from current relaxed struct.
    relaxed_stop, _current_distorted = _make_relaxed_stopping_site(doc, host, name="Relaxed 1")
    old_distorted_id = uuid4()
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())

    uep_row = add_manual_row(
        doc, (0.75, 0.75, 0.75), label="UEP asym", magnetic_structure_id=mag.id
    )
    uep_row.legacy_owner = "ws-uep-asym"
    rel_row = add_row_from_stopping_site(
        doc,
        relaxed_stop.id,
        label="Relaxed mismatch",
        magnetic_structure_id=mag.id,
        include_distortion=True,
    )
    rel_row.legacy_owner = "ws-rel-mismatch"
    # Store existing field results without calculated_fingerprint (simulating raw step 10->11).
    rec_rel = store_row_field_result(
        doc,
        rel_row.id,
        kind="commensurate",
        results=[{"site_label": "Rel", "total_T": [0, 0, 0.2]}],
    )
    assert rec_rel is not None
    rel_row.calculated_fingerprint = None

    doc.ui_state["magnetic_field_workspaces"] = [
        {
            "id": "ws-uep-asym",
            "title": "UEP asym",
            "form": {
                "selected_muon_site": {
                    "source": UEP_SITE_SOURCE,
                    "label": "UEP site 1",
                    "fractional_position": [0.75, 0.75, 0.75],
                    "properties": {
                        "source_job_id": str(uep_job_id),
                        "cluster": {"representative_index": 0},
                    },
                }
            },
        },
        {
            "id": "ws-rel-mismatch",
            "title": "Relaxed mismatch",
            "form": {
                "selected_muon_site": {
                    "source": "relaxation_clustering",
                    "label": "Relaxed 1",
                    "fractional_position": [0.5, 0.0, 0.0],
                    "distortion_structure_id": str(old_distorted_id),
                    "include_distortion": True,
                }
            },
        },
    ]

    # 3. Also verify host_spins marker payload finalizes from atomic_spins into canonical model.
    from mufinder.domain.models import SavedMagneticStructure

    spins_entry = SavedMagneticStructure(
        name="CoO spins",
        host_structure_id=host.id,
        model={"source": "host_spins", "atomic_spins": [2.5, 0.0, 0.0, 0.0]},
    )
    doc.magnetic_structures[spins_entry.id] = spins_entry

    finalize_migrated_magnetic_field_entities(doc)

    # Asymmetric UEP row preserved its exact (0.75, 0.75, 0.75) position instead of jumping to 0.25.
    assert uep_row.stopping_site_id is None
    assert uep_row.manual_fractional_position == (0.75, 0.75, 0.75)

    # Relaxed row with mismatched saved distortion_structure_id stays EDITED (not COMPLETED).
    assert rel_row.calculated_fingerprint is None
    assert magnetic_field_row_status(doc, rel_row) == MagneticFieldRowStatus.EDITED

    # Host-spins SavedMagneticStructure converted to canonical MagneticStructureModel with mz=2.5.
    mz = magnetic_structure_model(spins_entry).components[0].terms[0].coefficient.real[2]
    assert mz == pytest.approx(2.5)


def test_prepared_worker_metadata_and_contact_unit_alias_roundtrip(tmp_path: Path) -> None:
    from uuid import uuid4

    import numpy as np

    from mufinder.domain.models import STOPPING_SITE_UEP_ORIGIN, StoppingSite
    from mufinder.science.demagnetization import VoxelMask
    from mufinder.services.magnetic_field_results import (
        PLATE_METHOD_VERSION,
        PLATE_METHOD_VERSION_KEY,
        UEP_SITE_SOURCE,
    )

    root = tmp_path / "prepared_meta.mufinder"
    service = ProjectService()
    doc = service.create_project(root, "PreparedMeta")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
    photo_sample = create_sample(
        doc,
        name="Photo plate",
        sample=DemagnetizingSample(
            shape="image_plate",
            plate_mask=VoxelMask.from_array(np.ones((4, 4), dtype=bool)),
            plate_size=(2.0, 2.0),
            plate_thickness=0.2,
        ),
    )
    uep_job_id = uuid4()
    uep_stop = StoppingSite(
        name="UEP 1",
        host_structure_id=host.id,
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        representative_job_id=uep_job_id,
        fractional_position=[0.5, 0.0, 0.0],
    )
    doc.stopping_sites[uep_stop.id] = uep_stop

    row = add_row_from_stopping_site(
        doc,
        uep_stop.id,
        label="UEP plate row",
        magnetic_structure_id=mag.id,
        sample_id=photo_sample.id,
        contact_coupling=0.4,
        contact_coupling_unit="a^-3",
    )
    # Alias canonicalized on creation!
    assert row.contact_coupling_unit == "angstrom^-3"

    request = prepare_magnetic_field_calculation_for_row(doc, row.id)
    assert request.site_source == UEP_SITE_SOURCE
    assert request.uses_image_plate is True
    assert request.source_job_id == uep_job_id

    # Edit row from UEP + image_plate to manual + no sample while worker is running!
    update_row(doc, row.id, manual_fractional_position=(0.5, 0.5, 0.0), sample_id=None)

    record = store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "UEP 1", "total_T": [0.0, 0.0, 0.2]}],
        request=request,
    )
    # Metadata comes from prepared request, NOT live row!
    assert record.data["site_source"] == UEP_SITE_SOURCE
    assert record.data[PLATE_METHOD_VERSION_KEY] == PLATE_METHOD_VERSION
    assert record.data["source_job_id"] == str(uep_job_id)
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED

    # A completed row created with "ang^-3" alias stays COMPLETED after save -> reload.
    row2 = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Alias row",
        magnetic_structure_id=mag.id,
        contact_coupling=0.5,
        contact_coupling_unit="ang^-3",
    )
    assert row2.contact_coupling_unit == "angstrom^-3"
    store_row_field_result(
        doc,
        row2.id,
        kind="commensurate",
        results=[{"site_label": "Alias", "total_T": [0.0, 0.0, 0.15]}],
    )
    service.save_project(doc)
    reloaded = ProjectService().load_project(root)
    assert (
        magnetic_field_row_status(reloaded, reloaded.magnetic_field_rows[row2.id])
        == MagneticFieldRowStatus.COMPLETED
    )


def test_apply_configure_patch_is_atomic_on_validation_failure(tmp_path: Path) -> None:
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowPatch,
        apply_magnetic_field_configure_patch,
    )

    service = ProjectService()
    doc = service.create_project(tmp_path / "atomic_patch.mufinder", "AtomicPatch")
    host = coo_structure()
    service.add_structure(doc, host)
    stop, _ = _make_relaxed_stopping_site(doc, host)

    relaxed_row = add_row_from_stopping_site(
        doc, stop.id, label="Relaxed row", include_equivalent_sites=True, include_distortion=False
    )
    manual_row = add_manual_row(
        doc, (0.5, 0.0, 0.0), label="Manual row", include_equivalent_sites=True
    )

    patch = MagneticFieldRowPatch(
        include_equivalent_sites=False,
        include_distortion=True,
        changed_fields=frozenset({"include_equivalent_sites", "include_distortion"}),
    )
    with pytest.raises(ValueError, match="relaxed structure"):
        apply_magnetic_field_configure_patch(doc, [relaxed_row.id, manual_row.id], patch)

    # Row 1 must remain completely untouched because Row 2 failed validation.
    assert relaxed_row.include_equivalent_sites is True
    assert relaxed_row.include_distortion is False
    assert manual_row.include_equivalent_sites is True


def test_apply_configure_patch_reports_sampled_rows_that_cannot_store_partial_component(
    tmp_path: Path,
) -> None:
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowPatch,
        apply_magnetic_field_configure_patch,
    )

    service = ProjectService()
    doc = service.create_project(tmp_path / "partial_comp.mufinder", "PartialComp")
    host = coo_structure()
    service.add_structure(doc, host)
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))

    row_with_vec = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="With vector",
        sample_id=sample.id,
        use_measured_magnetization=True,
        measured_magnetization=(1.0, 2.0, 3.0),
    )
    row_without_vec = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="No vector",
        sample_id=sample.id,
        use_measured_magnetization=False,
        measured_magnetization=None,
    )

    patch = MagneticFieldRowPatch(
        measured_magnetization_components=(None, None, 9.5),
        changed_fields=frozenset({"measured_magnetization"}),
    )
    outcome = apply_magnetic_field_configure_patch(
        doc, [row_with_vec.id, row_without_vec.id], patch
    )
    assert row_with_vec.measured_magnetization == pytest.approx((1.0, 2.0, 9.5))
    assert row_without_vec.measured_magnetization is None
    assert outcome.skipped_measured_magnetization_row_ids == (row_without_vec.id,)
    assert outcome.skipped_incomplete_vector_row_ids == (row_without_vec.id,)
    assert outcome.skipped_unsampled_row_ids == ()
    assert "no saved magnetisation vector" in outcome.skipped_measured_magnetization_message.lower()


def test_summarize_row_field_result_formats_commensurate_groups_distributions_and_warnings(
    tmp_path: Path,
) -> None:
    from mufinder.services.magnetic_field_results import UEP_SITE_SOURCE
    from mufinder.services.magnetic_field_rows import (
        row_has_custom_parameters,
        summarize_row_field_result,
    )

    service = ProjectService()
    doc = service.create_project(tmp_path / "summary.mufinder", "Summary")
    host = coo_structure()
    service.add_structure(doc, host)
    mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Site 1", magnetic_structure_id=mag.id)

    assert row_has_custom_parameters(row) is False
    row.contact_coupling = 0.15
    assert row_has_custom_parameters(row) is True

    # Before any calculation.
    empty = summarize_row_field_result(doc, row)
    assert empty.text == "–"
    assert empty.warnings == ()

    # Single site (mult 1).
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "s1", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.5421}],
    )
    single = summarize_row_field_result(doc, row)
    assert single.text == "0.5421"
    assert single.warnings == ()

    # Single unique group with multiplicity 4.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[
            {"site_label": f"s{i}", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.5421}
            for i in range(4)
        ],
    )
    grouped = summarize_row_field_result(doc, row)
    assert grouped.text == "0.5421 (×4)"

    # Two distinct groups.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[
            {"site_label": f"a{i}", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.9260}
            for i in range(4)
        ]
        + [
            {"site_label": f"b{i}", "muon_position": [0.5, 0.0, 0.0], "magnitude_T": 1.8520}
            for i in range(2)
        ],
    )
    two = summarize_row_field_result(doc, row)
    assert two.text == "0.9260 (×4), 1.8520 (×2)"

    # Three+ distinct groups -> min–max range with group count + full list in tooltip.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[
            {"site_label": "a", "muon_position": [0.1, 0.1, 0.1], "magnitude_T": 0.3120},
            {"site_label": "b", "muon_position": [0.2, 0.2, 0.2], "magnitude_T": 0.5100},
            {"site_label": "c", "muon_position": [0.3, 0.3, 0.3], "magnitude_T": 0.8415},
        ],
    )
    many = summarize_row_field_result(doc, row)
    assert many.text == "0.3120–0.8415 (3 groups)"
    assert "0.5100" in many.tooltip

    # Incommensurate distribution + unrelaxed UEP site warning.
    store_row_field_result(
        doc,
        row.id,
        kind="distribution",
        site_source=UEP_SITE_SOURCE,
        results=[
            {
                "site_label": "s1",
                "muon_position": [0.25, 0.25, 0.25],
                "fields_T": [[0.0, 0.0, 0.12], [0.0, 0.0, 0.34], [0.0, 0.0, 0.482]],
            }
        ],
    )
    dist = summarize_row_field_result(doc, row)
    assert dist.text == "0.3140 (0.120–0.482) ⚠"
    assert dist.warnings
    assert "unrelaxed" in dist.tooltip.lower()

    # Raw fields_T takes exact precedence over a coarse histogram on the same payload.
    store_row_field_result(
        doc,
        row.id,
        kind="distribution",
        results=[
            {
                "site_label": "raw_exact",
                "muon_position": [0.25, 0.25, 0.25],
                "fields_T": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                "histogram_centres_T": [0.25, 0.75],
                "histogram_counts": [1.0, 1.0],
            }
        ],
    )
    raw_summary = summarize_row_field_result(doc, row)
    assert raw_summary.text == "0.5000 (0.000–1.000)"

    # Compact entries with unlike statistics (histogram vs RMS-only) are not averaged together.
    store_row_field_result(
        doc,
        row.id,
        kind="distribution",
        results=[
            {
                "site_label": "hist_only",
                "muon_position": [0.25, 0.25, 0.25],
                "histogram_edges_T": [0.1, 0.3, 0.5],
                "histogram_counts": [2.0, 2.0],
            },
            {
                "site_label": "rms_only",
                "muon_position": [0.5, 0.0, 0.0],
                "histogram_counts": ["bad"],
                "total_rms_T": 0.42,
            },
        ],
    )
    mixed_summary = summarize_row_field_result(doc, row)
    assert mixed_summary.text == "~0.3000 (0.100–0.500), RMS 0.4200 T"
    assert "RMS 0.4200 T" in mixed_summary.tooltip

    # row_site_text matches Magnetic Fields convention for missing manual position.
    from mufinder.domain.models import MagneticFieldRow
    from mufinder.services.magnetic_field_rows import row_site_text

    row_no_pos = MagneticFieldRow(
        label="Empty", stopping_site_id=None, manual_fractional_position=None
    )
    assert row_site_text(doc, row_no_pos) == "Manual unavailable"
