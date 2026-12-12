"""Tests for :mod:`mufinder.services.energy_barrier_hops`: the read-only hop projection."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pytest

from mufinder.castep_io.ts_parser import parse_transition_state_file
from mufinder.domain.charge_states import muon_charge_state_prefix
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Result
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.services.energy_barrier_hops import (
    EnergyBarrierHopProjection,
    energy_barrier_hop_projection,
)
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.project_document import definitions_for_stage
from mufinder.services.project_service import ProjectService
from mufinder.services.source_candidates import (
    PhononZpeSource,
    eligible_energy_barrier_endpoint_candidates,
)
from mufinder.services.stopping_sites import create_transition_state_site
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_SET_CALC_TYPE

from tests.support.muon_sites import add_second_charge_state_relaxation
from tests.support.energy_barriers import (
    NEB_TS_FIXTURE,
    add_band,
    attach_comparable_relaxation_rows,
    attach_endpoint_energies_and_zpe,
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
)


def _projection(document, key: str, *, images=None) -> EnergyBarrierHopProjection | None:
    """Project ``key`` with the NEB definitions the Energy Barriers controller passes."""

    definitions = definitions_for_stage(
        document, WorkflowStage.ENERGY_BARRIERS, calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE
    )
    return energy_barrier_hop_projection(
        document,
        key,
        definition=definitions[0] if definitions else None,
        definitions=definitions,
        path_definitions=definitions,
        band_images=lambda _result: images,
    )


def _link(definition: CalculationDefinition, key: str, site_id: UUID) -> None:
    configuration = definition.parameters["configuration"]
    configuration.setdefault("row_settings", {})[key] = {"saddle_site_id": str(site_id)}


def _bind(definition: CalculationDefinition, key: str, job_id: UUID) -> None:
    definition.parameters["job_ids_by_label"][key] = str(job_id)


def _comparable_endpoints_and_saddle(service, document, source, **saddle_kwargs):
    """Endpoints at -100.000 and -100.010 eV and a relaxed saddle at -99.950 eV, all comparable."""

    attach_endpoint_energies_and_zpe(
        service,
        document,
        source,
        reactant_energy_eV=-100.000,
        product_energy_eV=-100.010,
        reactant_zpe_eV=0.600,
        product_zpe_eV=0.580,
    )
    record, job, structure, phonon = seed_relaxed_transition_state(
        service, document, total_energy_eV=-99.950, **saddle_kwargs
    )
    attach_comparable_relaxation_rows(
        document,
        [
            document.jobs[UUID(source["reactant_job_id"])],
            document.jobs[UUID(source["product_job_id"])],
            job,
        ],
    )
    return record, job, structure, phonon


def test_a_hop_with_no_link_and_no_job_gives_its_identity_only(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, _root = seed_energy_barriers_document(service, tmp_path)

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.key == "source-key"
    assert projection.name == energy_barrier_hop_names(document)["source-key"]
    assert projection.name == "siteA → siteB"
    assert projection.length_ang == pytest.approx(2.5)
    assert projection.charge_state == "positive_muon"
    assert projection.initial_run_id == UUID(source["reactant_run_id"])
    assert projection.final_run_id == UUID(source["product_run_id"])
    assert projection.is_result_only is False
    assert projection.is_stale is False
    assert projection.link.is_auto
    assert projection.submitted_seed is None
    assert projection.seed_differs_from_link is False
    assert projection.saddle is None
    assert projection.direct is None
    assert projection.neb is None
    assert projection.neb_job_id is None
    assert projection.neb_job_status == ""
    assert projection.band_key == ""


def test_an_unknown_path_key_has_no_projection(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)

    assert _projection(document, "no-such-key") is None
    assert _projection(document, "") is None


def test_a_linked_unrelaxed_saddle_reads_its_staged_row_and_gives_no_direct_energy(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record = create_transition_state_site(document, (0.5, 0.25, 0.25), name="Draft TS")
    _link(definition, "source-key", record.id)

    unstaged = _projection(document, "source-key")
    assert unstaged is not None
    assert unstaged.link.site_id == record.id
    assert unstaged.link.name == "Draft TS"
    assert not unstaged.link.is_auto
    assert unstaged.saddle is not None
    assert unstaged.saddle.is_relaxed is False
    assert unstaged.saddle.relaxation_status == "unrelaxed"
    assert unstaged.saddle.relaxation_row_key == ""
    assert unstaged.saddle.muon_force_eV_per_A is None
    assert unstaged.saddle.hessian is None
    assert unstaged.saddle.phonon_job_id is None
    assert unstaged.direct is not None
    assert unstaged.direct.comparable is False
    assert unstaged.direct.forward_eV is None
    assert any("not been structurally relaxed" in text for text in unstaged.direct.caveats)

    # Staged in Muon Sites > Relaxations: the projection names the owner row.
    staged = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        parameters={
            "job_ids_by_label": {},
            "configuration": {
                "rows": [
                    {
                        "label": "draft_ts",
                        "site_id": str(record.representative_site_id),
                        "charge_state": "positive_muon",
                    }
                ]
            },
        },
    )
    document.calculations[staged.id] = staged

    projection = _projection(document, "source-key")
    assert projection is not None and projection.saddle is not None
    assert projection.saddle.relaxation_status == "staged"
    prefix = muon_charge_state_prefix("positive_muon")
    assert projection.saddle.relaxation_row_key == f"{prefix}:draft_ts"
    assert projection.saddle.relaxation_job_id is None


def test_a_linked_relaxed_saddle_with_a_muon_hessian_gives_direct_energies(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, job, _structure, phonon = _comparable_endpoints_and_saddle(
        service, document, source, name="Relaxed TS", phonon_zpe_eV=0.500
    )
    assert phonon is not None
    _link(definition, "source-key", record.id)

    projection = _projection(document, "source-key")

    assert projection is not None
    saddle = projection.saddle
    assert saddle is not None
    assert saddle.site_id == record.id
    assert saddle.is_relaxed is True
    assert saddle.relaxation_status == "relaxed"
    assert saddle.relaxation_job_id == job.id
    assert saddle.relaxation_row_key == f"{muon_charge_state_prefix('positive_muon')}:{job.label}"
    assert saddle.source_key == record.source_key
    assert saddle.hessian_verdict is not None
    assert saddle.zpe_source is PhononZpeSource.CURRENT
    assert saddle.zpe_eV == pytest.approx(0.500)
    assert saddle.phonon_result_id == phonon.id
    assert saddle.phonon_job_id is not None
    assert saddle.phonon_job_state is JobStatus.COMPLETED

    direct = projection.direct
    assert direct is not None and direct.method == "direct"
    assert direct.comparable is True
    assert direct.forward_eV == pytest.approx(0.050)
    assert direct.reverse_eV == pytest.approx(0.060)
    assert direct.endpoint_delta_eV == pytest.approx(-0.010)
    # Signed: ΔZPE = 0.500 − 0.600 = −0.100 eV takes the forward barrier below zero.
    assert direct.forward_with_zpe_eV == pytest.approx(-0.050)
    assert direct.reverse_with_zpe_eV == pytest.approx(-0.020)
    assert projection.neb is None


def test_a_recorded_muon_force_and_its_tolerance_come_from_the_relaxation(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, job, _structure, _phonon = seed_relaxed_transition_state(service, document)
    run = next(run for run in document.runs.values() if run.job_id == job.id)
    document.results[run.result_id].data.update(
        {"unconstrained_muon_force_eV_per_A": 0.012, "geom_force_tol_eV_per_A": 0.02}
    )
    _link(definition, "source-key", record.id)

    projection = _projection(document, "source-key")

    assert projection is not None and projection.saddle is not None
    assert projection.saddle.muon_force_eV_per_A == pytest.approx(0.012)
    assert projection.saddle.force_tolerance_eV_per_A == pytest.approx(0.02)
    assert projection.saddle.muon_force_constraint == ""


def test_a_band_keeps_its_submitted_seed_apart_from_a_later_live_link(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    seeded, _j1, _s1, _p1 = seed_relaxed_transition_state(service, document, name="TS seed")
    later, _j2, _s2, _p2 = seed_relaxed_transition_state(
        service, document, name="TS later", host_fractional=(0.5, 0.40, 0.25)
    )
    job, result = add_band(service, document)
    result.data.update(
        {
            "seeding_mode": "relaxed_ts",
            "seeded_saddle_site_id": str(seeded.id),
            "seeded_saddle_site_name": "TS seed",
        }
    )
    _bind(definition, "source-key", job.id)
    _link(definition, "source-key", later.id)
    service.save_project(document)
    document = service.load_project(document.project_root)

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.submitted_seed is not None
    assert projection.submitted_seed.job_id == job.id
    assert projection.submitted_seed.seeding_mode == "relaxed_ts"
    assert projection.submitted_seed.saddle_site_id == seeded.id
    assert projection.submitted_seed.saddle_site_name == "TS seed"
    assert projection.link.site_id == later.id
    assert projection.link.name == "TS later"
    assert projection.seed_differs_from_link is True
    assert projection.neb_job_id == job.id
    assert projection.neb_job_state is JobStatus.COMPLETED
    assert projection.neb_job_status == "completed"
    assert projection.band_key == str(result.id)
    assert projection.neb is not None and projection.neb.method == "neb"
    assert projection.neb.forward_eV == pytest.approx(0.2)

    # Linking the seed again makes the two agree.
    reopened = next(
        item
        for item in document.calculations.values()
        if item.calc_type == NUDGED_ELASTIC_BAND_SET_CALC_TYPE
    )
    _link(reopened, "source-key", seeded.id)
    relinked = _projection(document, "source-key")
    assert relinked is not None and relinked.seed_differs_from_link is False


def test_a_band_seeded_from_idpp_reads_as_auto(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    job, result = add_band(service, document)
    result.data["seeding_mode"] = "auto_idpp"
    _bind(definition, "source-key", job.id)

    projection = _projection(document, "source-key")

    assert projection is not None and projection.submitted_seed is not None
    assert projection.submitted_seed.seeding_mode == "auto_idpp"
    assert projection.submitted_seed.saddle_site_id is None
    assert projection.link.is_auto
    assert projection.seed_differs_from_link is False


def test_a_band_submitted_before_seeds_were_recorded_never_reads_as_differing(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = seed_relaxed_transition_state(service, document)
    job, _result = add_band(service, document)
    _bind(definition, "source-key", job.id)
    _link(definition, "source-key", record.id)

    projection = _projection(document, "source-key")

    assert projection is not None and projection.submitted_seed is not None
    assert projection.submitted_seed.seeding_mode == ""
    assert projection.link.site_id == record.id
    assert projection.seed_differs_from_link is False


def test_direct_and_neb_energies_are_both_given_when_both_exist(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(service, document, source)
    band_job, _result = add_band(service, document)
    _bind(definition, "source-key", band_job.id)
    _link(definition, "source-key", record.id)

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.direct is not None and projection.neb is not None
    assert projection.direct.method == "direct"
    assert projection.direct.forward_eV == pytest.approx(0.050)
    assert projection.neb.method == "neb"
    assert projection.neb.comparable is True
    # The band's stored image energies: −1.0, −0.8, −0.9 eV.
    assert projection.neb.forward_eV == pytest.approx(0.2)
    assert projection.neb.reverse_eV == pytest.approx(0.1)
    assert projection.neb.endpoint_delta_eV == pytest.approx(0.1)


def test_a_peak_differs_from_the_linked_saddle_only_while_one_is_linked(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(service, document, source)
    job, result = add_band(service, document, NEB_TS_FIXTURE)
    result.data.update({"seeding_mode": "relaxed_ts", "seeded_saddle_site_id": str(record.id)})
    _bind(definition, "source-key", job.id)
    images = list(parse_transition_state_file(NEB_TS_FIXTURE).images)

    unlinked = _projection(document, "source-key", images=images)
    assert unlinked is not None and unlinked.link.is_auto
    assert unlinked.neb is not None and unlinked.neb.comparable is True
    assert unlinked.neb_geometries_differ is False

    _link(definition, "source-key", record.id)
    linked = _projection(document, "source-key", images=images)
    assert linked is not None and linked.neb_geometries_differ is True


def test_a_stale_endpoint_gives_its_reason_and_no_energies(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(service, document, source)
    _link(definition, "source-key", record.id)
    document.ui_state["energy_barriers_form"]["generated_sources"][0]["stale_reason"] = (
        "Endpoint relaxed again."
    )

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.is_stale is True
    assert projection.stale_reason == "Endpoint relaxed again."
    assert projection.direct is None
    assert projection.neb is None
    assert projection.saddle is not None


def test_a_band_without_its_path_is_a_result_only_projection(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    job, result = add_band(service, document)

    projection = _projection(document, str(result.id))

    assert projection is not None
    assert projection.is_result_only is True
    assert projection.name == job.label
    assert projection.length_ang is None
    assert projection.initial_run_id is None
    assert projection.link.is_auto
    assert projection.neb_job_id == job.id
    assert projection.band_key == str(result.id)
    assert projection.direct is None
    neb = projection.neb
    assert neb is not None
    assert neb.comparable is None
    assert neb.evaluation is None
    assert neb.forward_eV == pytest.approx(0.2)
    assert neb.reverse_eV == pytest.approx(0.1)
    assert neb.endpoint_delta_eV == pytest.approx(0.1)


def test_a_result_only_band_keeps_the_path_its_definition_recorded(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _ts_job, _structure, _phonon = seed_relaxed_transition_state(service, document)
    job, result = add_band(service, document)
    _bind(definition, "source-key", job.id)
    _link(definition, "source-key", record.id)
    # The path left the page and its endpoints are gone; the definition keeps its snapshot.
    document.ui_state["energy_barriers_form"]["generated_sources"] = []
    del document.sites[UUID(source["reactant_site_id"])]

    projection = _projection(document, str(result.id))

    assert projection is not None and projection.is_result_only
    assert projection.initial_run_id == UUID(source["reactant_run_id"])
    assert projection.final_run_id == UUID(source["product_run_id"])
    assert projection.length_ang == pytest.approx(2.5)
    assert projection.charge_state == "positive_muon"
    assert projection.link.site_id == record.id
    assert projection.saddle is not None and projection.saddle.site_id == record.id


def test_a_missing_linked_saddle_keeps_its_identity_and_matches_its_seed(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _ts_job, _structure, _phonon = seed_relaxed_transition_state(service, document)
    job, result = add_band(service, document)
    result.data.update({"seeding_mode": "relaxed_ts", "seeded_saddle_site_id": str(record.id)})
    _bind(definition, "source-key", job.id)
    _link(definition, "source-key", record.id)
    del document.stopping_sites[record.id]

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.link.site_id == record.id
    assert projection.link.stale_reason
    assert not projection.link.is_auto
    assert projection.saddle is None
    assert projection.seed_differs_from_link is False


def test_direct_energies_are_withheld_once_an_endpoint_is_relaxed_again(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(service, document, source)
    _link(definition, "source-key", record.id)
    before = _projection(document, "source-key")
    assert before is not None and before.direct is not None
    assert before.direct.forward_eV == pytest.approx(0.050)

    # A rerun of the initial site's job: a new run, and the site's link and energy follow it.
    site = document.sites[UUID(source["reactant_site_id"])]
    rerun = CalculationRun(
        job_id=UUID(source["reactant_job_id"]),
        status=JobStatus.COMPLETED,
        convergence_achieved=True,
        run_index=1,
    )
    rerun_result = Result(calculation_run_id=rerun.id, data={"final_energy_eV": -101.0})
    rerun.result_id = rerun_result.id
    document.runs[rerun.id] = rerun
    document.results[rerun_result.id] = rerun_result
    site.record_relaxation(rerun.id, total_energy_eV=-101.0, fractional_position=None)

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.initial_run_id == UUID(source["reactant_run_id"])
    direct = projection.direct
    assert direct is not None
    assert direct.comparable is False
    assert direct.forward_eV is None and direct.reverse_eV is None
    assert direct.endpoint_delta_eV is None
    assert any("initial site was relaxed again" in text for text in direct.caveats)


def test_a_positive_muon_hop_never_reads_the_muonium_run_of_its_site(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(service, document, source)
    site = document.sites[UUID(source["reactant_site_id"])]
    muonium_job, muonium_key = add_second_charge_state_relaxation(
        document,
        site,
        charge_state="muonium",
        species=("Si", "Si", "H:mu"),
        total_energy=-105.0,
    )
    _link(definition, "source-key", record.id)
    assert any(
        candidate.key == muonium_key and candidate.job.id == muonium_job.id
        for candidate in eligible_energy_barrier_endpoint_candidates(document)
    )

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.charge_state == "positive_muon"
    assert projection.initial_run_id == UUID(source["reactant_run_id"])
    assert projection.saddle is not None and projection.saddle.charge_state == "positive_muon"
    assert projection.direct is not None
    # Against the positive-muon run at −100.000 eV, not the muonium one at −105.0 eV.
    assert projection.direct.forward_eV == pytest.approx(0.050)
