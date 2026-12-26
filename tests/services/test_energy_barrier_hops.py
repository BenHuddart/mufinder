"""Tests for :mod:`mufinder.services.energy_barrier_hops`: the read-only hop projection."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mufinder.castep_io.ts_parser import parse_transition_state_file
from mufinder.domain.charge_states import muon_charge_state_prefix
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Result
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.services.energy_barrier_hops import (
    EnergyBarrierHopProjection,
    HopRowState,
    HopSaddles,
    energy_barrier_band_saddle,
    resolve_energy_barrier_saddle_link,
    band_has_strict_interior_peak,
    energy_barrier_hop_projection,
    energy_barrier_hop_row_state,
    energy_barrier_neb_line,
    energy_barrier_row_farms,
    hops_linking_transition_state,
    hops_through_site,
    saved_transition_state_actions,
)
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.job_monitoring import OwnerDisposition
from mufinder.services.project_document import definitions_for_stage
from mufinder.services.project_service import ProjectService
from mufinder.science.site_symmetry import SiteVerdict
from mufinder.services.source_candidates import (
    PhononZpeSource,
    eligible_energy_barrier_endpoint_candidates,
)
from mufinder.services.stopping_sites import create_transition_state_site
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
)

from tests.support.muon_sites import add_second_charge_state_relaxation
from tests.support.energy_barriers import (
    NEB_TS_FIXTURE,
    add_band,
    attach_comparable_relaxation_rows,
    attach_endpoint_energies_and_zpe,
    bind_muon_hessian,
    neb_job,
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
    seed_unrelaxed_transition_state,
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


def test_table_saddles_scan_each_list_once_and_preserve_link_priority(tmp_path: Path) -> None:
    class CountedSources(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    document, definition, _, _ = seed_energy_barriers_document(ProjectService(), tmp_path, paths=40)
    form = document.ui_state["energy_barriers_form"]
    config = definition.parameters["configuration"]
    keys = [item["key"] for item in config["sources"]]
    config["row_settings"] = {keys[0]: {"saddle_stale_reason": "active"}}
    form["row_settings"] = {key: {"saddle_stale_reason": "form"} for key in keys[:2]}
    form["generated_sources"].extend(
        [
            None,
            {"key": f" {keys[2]} ", "saddle_stale_reason": "first"},
            {"key": keys[2], "saddle_stale_reason": "second"},
        ]
    )
    for item in config["sources"][:4]:
        item["saddle_stale_reason"] = "definition"
    expected = [
        resolve_energy_barrier_saddle_link(document, definition, [definition], key) for key in keys
    ]
    assert [item[2] for item in expected[:5]] == ["active", "form", "first", "definition", ""]
    form["generated_sources"] = generated = CountedSources(form["generated_sources"])
    config["sources"] = stored = CountedSources(config["sources"])
    saddles = HopSaddles(document, definition, [definition])
    for key, link in zip(keys, expected, strict=True):
        resolved = saddles.resolve(key)
        assert resolved == link
        assert saddles.resolve(key) is resolved
    assert generated.scans == stored.scans == 1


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
    # A stale live saddle still takes precedence over the submitted seed.
    reopened.parameters["configuration"]["row_settings"]["source-key"]["saddle_stale_reason"] = (
        "stale"
    )
    live = HopSaddles(document, reopened, [reopened]).resolve("source-key")
    assert live == (document.stopping_sites[later.id], None, "stale")
    assert (
        energy_barrier_band_saddle(
            document, reopened, [reopened], "source-key", result.data, live_link=live
        )
        == live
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


# --- what each owner says, by its own query ------------------------------------------------


def _endpoint_keys(document, source) -> tuple[str, str]:
    projection = _projection(document, "source-key")
    assert projection is not None
    assert projection.initial_hessian is not None and projection.final_hessian is not None
    return projection.initial_hessian.source_key, projection.final_hessian.source_key


def test_a_hops_endpoint_hessians_come_from_quantum_corrections(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, _root = seed_energy_barriers_document(service, tmp_path)

    bare = _projection(document, "source-key")
    assert bare is not None
    assert bare.initial_hessian is not None and bare.final_hessian is not None
    assert bare.initial_hessian.disposition is OwnerDisposition.MISSING
    assert bare.final_hessian.disposition is OwnerDisposition.MISSING
    assert bare.same_site_endpoints is False

    initial_key, final_key = _endpoint_keys(document, source)
    bind_muon_hessian(service, document, initial_key, source_run_id=UUID(source["reactant_run_id"]))
    running, _none, _definition = bind_muon_hessian(
        service, document, final_key, status=JobStatus.ACTIVE
    )

    projection = _projection(document, "source-key")
    assert projection is not None
    assert projection.initial_hessian is not None and projection.final_hessian is not None
    assert projection.initial_hessian.disposition is OwnerDisposition.USABLE
    assert projection.final_hessian.disposition is OwnerDisposition.ACTIVE
    assert projection.final_hessian.job_id == running.id


def test_a_hop_between_images_of_one_site_has_one_endpoint_hessian(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    same = {
        **source,
        **{
            key.replace("reactant_", "product_"): value
            for key, value in source.items()
            if key.startswith("reactant_")
        },
        "path_end_fractional": [1.25, 0.25, 0.25],
    }
    document.ui_state["energy_barriers_form"]["generated_sources"] = [same]
    definition.parameters["configuration"]["sources"] = [same]

    projection = _projection(document, "source-key")

    assert projection is not None
    assert projection.initial_hessian is not None
    assert projection.final_hessian is None
    assert projection.same_site_endpoints is True


def test_a_linked_saddle_reads_its_relaxation_and_hessian_from_their_owners(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    record, job, _structure, phonon = _comparable_endpoints_and_saddle(
        service, document, source, phonon_zpe_eV=0.5
    )
    _link(definition, "source-key", record.id)

    projection = _projection(document, "source-key")

    assert projection is not None
    relaxation = projection.saddle_relaxation
    assert relaxation is not None
    assert relaxation.disposition is OwnerDisposition.USABLE
    assert relaxation.job_id == job.id
    assert relaxation.supercell_label == "Unit cell"
    hessian = projection.saddle_hessian
    assert hessian is not None and phonon is not None
    assert hessian.disposition is OwnerDisposition.USABLE
    assert hessian.result_id == phonon.id
    assert hessian.scope == "muon_only"
    assert projection.saddle_actions is not None
    assert projection.saddle_actions.can_stage is False


def test_two_hops_sharing_a_saddle_read_the_same_owner_lines(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path, paths=2)
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(
        service, document, source, phonon_zpe_eV=0.5
    )
    _link(definition, "source-key", record.id)
    _link(definition, "source-key-2", record.id)

    first = _projection(document, "source-key")
    second = _projection(document, "source-key-2")

    assert first is not None and second is not None
    assert first.saddle_relaxation == second.saddle_relaxation
    assert first.saddle_hessian == second.saddle_hessian
    assert first.initial_hessian == second.initial_hessian


def test_a_transition_state_without_a_site_to_stage_says_why(tmp_path: Path) -> None:
    from dataclasses import replace

    from mufinder.services.site_relaxations import SiteRelaxationLine

    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record = create_transition_state_site(document, (0.5, 0.25, 0.25), name="Draft TS")
    _link(definition, "source-key", record.id)
    projection = _projection(document, "source-key")
    assert projection is not None and projection.saddle is not None
    gone = SiteRelaxationLine(
        uuid4(), "positive_muon", OwnerDisposition.INELIGIBLE, reason="No site record."
    )

    actions = saved_transition_state_actions(document, replace(projection.saddle, relaxation=gone))

    assert not actions.can_stage
    assert actions.stage_unavailable_reason == "No site record."


def test_an_unrelaxed_saddle_reads_staged_from_its_row_in_any_definition(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record = create_transition_state_site(document, (0.5, 0.25, 0.25), name="Draft TS")
    _link(definition, "source-key", record.id)
    for label, site_id in (("other", uuid4()), ("draft_ts", record.representative_site_id)):
        rows_definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
            parameters={
                "job_ids_by_label": {},
                "configuration": {
                    "rows": [
                        {
                            "label": label,
                            "site_id": str(site_id),
                            "charge_state": "positive_muon",
                        }
                    ]
                },
            },
        )
        document.calculations[rows_definition.id] = rows_definition

    projection = _projection(document, "source-key")

    assert projection is not None and projection.saddle_relaxation is not None
    assert projection.saddle_relaxation.disposition is OwnerDisposition.STAGED
    # Staged already: it is not staged again.
    assert projection.saddle_actions is not None and not projection.saddle_actions.can_stage
    assert projection.saddle_actions.stage_unavailable_reason == (
        "This transition state is already staged in Muon Sites > Relaxations."
    )


def test_the_neb_line_reads_the_active_definitions_job(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)

    unrun = _projection(document, "source-key")
    assert unrun is not None and unrun.neb_line is not None
    assert unrun.neb_line.disposition is OwnerDisposition.MISSING
    assert unrun.row_state.status == "ready"

    job = neb_job(service, document, "neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    job.status = JobStatus.ACTIVE
    _bind(definition, "source-key", job.id)
    running = _projection(document, "source-key")
    assert running is not None and running.neb_line is not None
    assert running.neb_line.disposition is OwnerDisposition.ACTIVE
    assert running.neb_line.in_active_definition is True
    assert running.neb_job_id == job.id
    assert running.row_state.status == "active"
    assert running.row_state.can_change_saddle is False

    job.status = JobStatus.ENDED
    failed = _projection(document, "source-key")
    assert failed is not None and failed.neb_line is not None
    assert failed.neb_line.disposition is OwnerDisposition.ENDED
    assert failed.row_state.can_change_saddle is True


def test_the_neb_line_finds_a_job_bound_by_an_earlier_definition(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    definition.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    job, result = add_band(service, document)
    _bind(definition, "source-key", job.id)
    newer = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={
            "job_ids_by_label": {},
            "configuration": dict(definition.parameters["configuration"]),
        },
    )
    newer.created_at = datetime(2024, 1, 1, tzinfo=UTC)
    document.calculations[newer.id] = newer

    projection = _projection(document, "source-key")

    assert projection is not None and projection.neb_line is not None
    assert projection.neb_line.job_id == job.id
    assert projection.neb_line.definition_id == definition.id
    assert projection.neb_line.in_active_definition is False
    assert projection.neb_line.disposition is OwnerDisposition.USABLE
    assert projection.neb_line.band_key == str(result.id)


def test_a_stale_hop_without_a_job_is_ineligible_to_run(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    document.ui_state["energy_barriers_form"]["generated_sources"][0]["stale_reason"] = (
        "Endpoint relaxed again."
    )

    projection = _projection(document, "source-key")

    assert projection is not None and projection.neb_line is not None
    assert projection.neb_line.disposition is OwnerDisposition.INELIGIBLE
    assert projection.neb_line.reason == "Endpoint relaxed again."
    assert projection.row_state == HopRowState("stale endpoint", stale=True)
    assert projection.row_state.can_change_saddle is False


def test_the_hop_row_state_keeps_an_active_jobs_status_whatever_went_stale() -> None:
    assert energy_barrier_hop_row_state("running", endpoint_stale_reason="x") == HopRowState(
        "running"
    )
    assert energy_barrier_hop_row_state("ready", endpoint_stale_reason="x") == HopRowState(
        "stale endpoint", stale=True
    )
    assert energy_barrier_hop_row_state("ready", saddle_stale_reason="y") == HopRowState(
        "stale saddle", saddle_stale=True
    )
    # A finished band keeps its status when only its saddle went stale.
    assert energy_barrier_hop_row_state(
        "completed", saddle_stale_reason="y", has_band=True
    ) == HopRowState("completed")
    assert energy_barrier_hop_row_state("").status == "ready"


def test_a_hops_farms_and_configuration_come_from_its_row_settings(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(
        service, tmp_path, row_settings={"num_farms": 4}
    )

    projection = _projection(document, "source-key")

    assert projection is not None
    assert (projection.farms, projection.configured) == (4, True)
    assert energy_barrier_row_farms(definition, "source-key-none") == (1, False)
    assert energy_barrier_row_farms(None, "source-key") == (1, False)


def test_a_band_can_promote_its_peak_only_when_it_is_strictly_inside(tmp_path: Path) -> None:
    images = list(parse_transition_state_file(NEB_TS_FIXTURE).images)

    assert band_has_strict_interior_peak(images) is True
    assert band_has_strict_interior_peak(None) is False
    assert band_has_strict_interior_peak(images[:1]) is False


def test_a_neb_job_reads_its_newest_band(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    job, first = add_band(service, document)
    first.created_at = datetime(2024, 1, 1, tzinfo=UTC)
    again = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, run_index=1)
    newest = Result(
        calculation_run_id=again.id,
        result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        data=dict(first.data),
    )
    newest.created_at = datetime(2025, 1, 1, tzinfo=UTC)
    again.result_id = newest.id
    document.runs[again.id] = again
    document.results[newest.id] = newest
    _bind(definition, "source-key", job.id)

    line = energy_barrier_neb_line(
        document, "source-key", definition=definition, definitions=[definition]
    )

    assert line.disposition is OwnerDisposition.USABLE
    assert line.band_key == str(newest.id)


def test_the_hops_linking_a_transition_state_are_listed(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path, paths=3)
    linked = seed_unrelaxed_transition_state(document, name="TS shared")
    other = seed_unrelaxed_transition_state(
        document, name="TS other", host_fractional=(0.5, 0.3, 0.25)
    )
    rows = definition.parameters["configuration"].setdefault("row_settings", {})
    rows["source-key"] = {"saddle_site_id": str(linked.id)}
    rows["source-key-2"] = {"saddle_site_id": str(other.id)}
    rows["source-key-3"] = {"saddle_source_key": linked.source_key}

    assert hops_linking_transition_state(document, definition, [definition], linked.id) == (
        "source-key",
        "source-key-3",
    )
    assert hops_linking_transition_state(document, definition, [definition], other.id) == (
        "source-key-2",
    )
    assert hops_linking_transition_state(None, definition, [definition], linked.id) == ()
    # A stale link is not live.
    rows["source-key"]["saddle_stale_reason"] = "Endpoint moved."
    assert hops_linking_transition_state(document, definition, [definition], linked.id) == (
        "source-key-3",
    )


def test_hops_through_a_site_are_those_starting_or_ending_there_in_its_charge_state(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _definition, source, _root = seed_energy_barriers_document(service, tmp_path, paths=2)
    site = document.sites[UUID(source["reactant_site_id"])]
    _job, muonium_key = add_second_charge_state_relaxation(
        document, site, charge_state="muonium", species=("Si", "Si", "H:mu")
    )

    assert hops_through_site(document, source["reactant_site_id"]) == (
        "source-key",
        "source-key-2",
    )
    assert hops_through_site(document, source["product_site_id"]) == (
        "source-key",
        "source-key-2",
    )
    # The site's muonium relaxation is another source, which no hop uses.
    assert hops_through_site(document, muonium_key) == ()
    assert hops_through_site(document, "") == ()
    assert hops_through_site(None, source["reactant_site_id"]) == ()


def _hop_discovery(document):
    from mufinder.science.energy_barriers import discover_transition_state_candidates
    from mufinder.services.source_candidates import eligible_energy_barrier_source_candidates

    (hop,) = eligible_energy_barrier_source_candidates(document)
    discovery = discover_transition_state_candidates(
        pristine_structure=document.structures[document.project.host_structure_id],
        reactant_structure=hop.reactant.structure,
        product_structure=hop.product.structure,
        start_fractional=hop.path.start_fractional,
        end_fractional=hop.path.end_fractional,
    )
    return hop, discovery


@pytest.fixture(scope="module")
def _cached_default_hop_discovery(tmp_path_factory: pytest.TempPathFactory):
    """Compute the default seeded hop and its Voronoi/IDPP discovery once per module."""

    service = ProjectService()
    root = tmp_path_factory.mktemp("energy_barrier_hops")
    base_document, _definition, source, _project_root = seed_energy_barriers_document(service, root)
    hop, discovery = _hop_discovery(base_document)
    return base_document, source, hop, discovery


@pytest.fixture
def default_hop_discovery(_cached_default_hop_discovery):
    """Isolated copy of the default seeded document with its cached ``(hop, discovery)``."""

    base_document, source, hop, discovery = _cached_default_hop_discovery
    document, cloned_source, cloned_hop = copy.deepcopy((base_document, source, hop))
    return document, cloned_source, cloned_hop, discovery


def _moved_to(candidate, unwrapped):
    """``candidate`` placed at ``unwrapped`` (and its wrapped point)."""

    import numpy as np

    wrapped = tuple(float(v) for v in np.asarray(unwrapped, dtype=float) % 1.0)
    return replace(
        candidate,
        fractional_position=wrapped,
        unwrapped_fractional_position=tuple(float(v) for v in unwrapped),
    )


def _matched(result):
    return [
        (candidate.fractional_position, candidate.catalogue_matches)
        for candidate in result.candidates
        if candidate.catalogue_matches
    ]


def test_a_relaxed_transition_state_at_a_candidate_is_matched_with_its_records(
    default_hop_discovery,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches
    from mufinder.services.source_candidates import eligible_energy_barrier_source_candidates

    service = ProjectService()
    document, source, _hop, discovery = default_hop_discovery
    record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(service, document, source)
    (hop,) = eligible_energy_barrier_source_candidates(document)

    result = transition_state_catalogue_matches(document, hop, discovery)

    matched = _matched(result)
    # The hop's midpoint, and the exchange-axis point 0.02 Å from it.
    assert [position for position, _matches in matched][0] == pytest.approx((0.5, 0.25, 0.25))
    assert len(matched) == 2
    (key,) = {match.key for _position, matches in matched for match in matches}
    assert all(not match.symmetry_copy for _p, matches in matched for match in matches)
    readout = result.sites[key]
    assert readout.name == record.name == "TS 1"
    assert readout.is_transition_state
    assert readout.charge_state == "positive_muon"
    assert readout.endpoint == ""
    assert readout.run_label
    assert not readout.hessian.has_result
    # The relaxations are comparable, so its energy against the initial site is given.
    assert readout.relative_energy_eV == pytest.approx(0.050)
    # Nothing is changed: the candidates still carry their own verdicts.
    assert [c.verdict for c in result.candidates] == [c.verdict for c in discovery.candidates]
    # The site is on the hop's exchange axis at sampled candidates: they gain the method.
    assert "catalogue_site" in result.candidates[0].generating_methods


def test_a_match_gives_no_energy_unless_the_relaxations_are_comparable(
    default_hop_discovery,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, _source, hop, discovery = default_hop_discovery
    seed_relaxed_transition_state(service, document, total_energy_eV=-99.95)

    result = transition_state_catalogue_matches(document, hop, discovery)

    (readout,) = result.sites.values()
    assert readout.relative_energy_eV is None


def test_a_catalogued_site_on_the_exchange_plane_is_listed_as_a_candidate(
    default_hop_discovery,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, _source, hop, discovery = default_hop_discovery
    # On the mirror half-way along the hop, 0.43 Å from it and from any sampled point.
    record, *_rest = seed_relaxed_transition_state(
        service, document, name="TS plane", host_fractional=(0.5, 0.2, 0.32)
    )

    result = transition_state_catalogue_matches(document, hop, discovery)

    added = [c for c in result.candidates if c.source == "catalogue_site"]
    assert len(result.candidates) == len(discovery.candidates) + len(added)
    assert [c.unwrapped_fractional_position for c in added] == [
        pytest.approx((0.5, 0.2, 0.32)),
        pytest.approx((0.5, 0.32, 0.2)),
    ]
    assert {c.verdict for c in added} == {SiteVerdict.EXCHANGE_PLANE}
    assert [c.hop_distance_ang for c in added] == [pytest.approx(0.43, abs=0.005)] * 2
    own, copy_ = (c.catalogue_matches for c in added)
    ((own_match,), (copy_match,)) = own, copy_
    assert own_match.distance_ang == pytest.approx(0.0, abs=1e-6)
    assert not own_match.symmetry_copy
    assert copy_match.symmetry_copy
    assert result.sites[own_match.key].name == record.name


@pytest.mark.slow
def test_a_catalogued_site_on_a_hop_longer_than_the_cell_is_taken_on_its_swap_plane(
    tmp_path: Path,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    # The final site two cells further on: the hop's mirror is at x = 1.5, and copies
    # of the catalogued site at x = 0.5, 1.5 and 2.5 are all as near the hop.
    longer = {**source, "path_end_fractional": [2.75, 0.25, 0.25], "path_length_ang": 12.5}
    document.ui_state["energy_barriers_form"]["generated_sources"] = [longer]
    definition.parameters["configuration"]["sources"] = [longer]
    seed_relaxed_transition_state(
        service, document, name="TS plane", host_fractional=(0.5, 0.2, 0.32)
    )
    hop, discovery = _hop_discovery(document)

    result = transition_state_catalogue_matches(document, hop, discovery)

    added = [c for c in result.candidates if "catalogue_site" in c.generating_methods]
    assert added
    assert {round(c.unwrapped_fractional_position[0], 6) for c in added} == {1.5}
    assert {c.verdict for c in added} <= {SiteVerdict.EXCHANGE_PLANE, SiteVerdict.EXCHANGE_AXIS}


def test_an_end_match_is_judged_at_the_ends_discovery_unwrapped(
    _cached_default_hop_discovery,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    document, _source, hop, discovery = _cached_default_hop_discovery
    # Discovery carried the hop a cell on from where the stored path has it.
    shifted = [
        replace(
            c,
            start_fractional=(c.start_fractional[0] + 1.0, *c.start_fractional[1:]),
            end_fractional=(c.end_fractional[0] + 1.0, *c.end_fractional[1:]),
        )
        for c in discovery.candidates
    ]
    end = shifted[0].end_fractional
    moved = replace(discovery, candidates=(_moved_to(shifted[0], end), *shifted[1:]))

    result = transition_state_catalogue_matches(document, hop, moved)

    at_end = {m.key: m.symmetry_copy for m in result.candidates[0].catalogue_matches}
    assert at_end[hop.product.key] is False


def test_an_end_match_gives_the_distance_to_that_end(_cached_default_hop_discovery) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    document, _source, hop, discovery = _cached_default_hop_discovery
    # The candidate is at the final site's relaxed muon; the hop's end, as discovery
    # carried it, is 0.08 Å along x from there.
    first, *rest = discovery.candidates
    site = tuple(float(v) for v in first.end_fractional)
    shifted_end = (site[0] + 0.08 / 5.0, *site[1:])
    moved = replace(
        discovery,
        candidates=(_moved_to(replace(first, end_fractional=shifted_end), site), *rest),
    )

    result = transition_state_catalogue_matches(document, hop, moved)

    (match,) = [m for m in result.candidates[0].catalogue_matches if m.key == hop.product.key]
    assert not match.symmetry_copy
    assert match.distance_ang == pytest.approx(0.08, abs=1e-6)
    distances = [m.distance_ang for m in result.candidates[0].catalogue_matches]
    assert distances == sorted(distances)


def test_a_catalogued_site_in_another_charge_state_is_not_listed(default_hop_discovery) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, _source, hop, discovery = default_hop_discovery
    seed_relaxed_transition_state(
        service,
        document,
        name="TS Mu plane",
        host_fractional=(0.5, 0.2, 0.32),
        charge_state="muonium",
    )

    result = transition_state_catalogue_matches(document, hop, discovery)

    assert result.candidates == discovery.candidates


def test_catalogued_candidates_are_kept_until_the_catalogue_changes(
    default_hop_discovery,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, _source, hop, discovery = default_hop_discovery
    cache: dict = {}

    first = transition_state_catalogue_matches(
        document, hop, discovery, geometry_cache=cache, cache_key="hop"
    )
    again = transition_state_catalogue_matches(
        document, hop, discovery, geometry_cache=cache, cache_key="hop"
    )
    assert again.candidates is first.candidates

    seed_relaxed_transition_state(
        service, document, name="TS plane", host_fractional=(0.5, 0.2, 0.32)
    )
    changed = transition_state_catalogue_matches(
        document, hop, discovery, geometry_cache=cache, cache_key="hop"
    )
    assert len(changed.candidates) == len(first.candidates) + 2
    assert list(cache) == ["hop"]


def test_a_site_relaxed_in_another_charge_state_is_not_matched(default_hop_discovery) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, _source, hop, discovery = default_hop_discovery
    seed_relaxed_transition_state(service, document, name="TS Mu", charge_state="muonium")

    result = transition_state_catalogue_matches(document, hop, discovery)

    assert _matched(result) == []
    assert result.sites == {}
    assert result.candidates == discovery.candidates


def test_a_candidate_on_a_copy_of_the_final_site_is_a_symmetry_copy(
    _cached_default_hop_discovery,
) -> None:
    import numpy as np

    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    document, _source, hop, discovery = _cached_default_hop_discovery
    end = np.asarray(hop.path.end_fractional, dtype=float)
    lattice = np.asarray(hop.reactant.structure.lattice_vectors, dtype=float)
    rotations, translations = discovery.operations
    images = [
        rotation @ end + translation for rotation, translation in zip(rotations, translations)
    ]
    copy_image = next(
        image
        for image in images
        if np.linalg.norm(((image - end + 0.5) % 1.0 - 0.5) @ lattice) > 1.0
    )
    first, second, *rest = discovery.candidates
    moved = replace(
        discovery,
        candidates=(
            _moved_to(first, tuple(float(v) for v in end)),
            _moved_to(second, tuple(float(v) for v in copy_image)),
            *rest,
        ),
    )

    result = transition_state_catalogue_matches(document, hop, moved)

    at_end, at_copy = result.candidates[0], result.candidates[1]
    # The final site is at its own end; the initial site, an image of the same
    # site class here, reaches it only as a copy.
    assert {m.key: m.symmetry_copy for m in at_end.catalogue_matches} == {
        hop.product.key: False,
        hop.reactant.key: True,
    }
    assert {m.key: m.symmetry_copy for m in at_copy.catalogue_matches}[hop.product.key] is True
    assert result.sites[hop.product.key].endpoint == "final"
    assert not result.sites[hop.product.key].is_transition_state


def test_a_hop_add_hops_found_invalid_says_so_with_a_job_or_without(tmp_path: Path) -> None:
    from mufinder.services.energy_barrier_hops import INVALID_HOP_STATUS

    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    reason = (
        "Not listed by Add hops: this hop is not valid under spin-preserving symmetry. "
        "Relax a muon at that position separately and add the hop to it."
    )
    document.ui_state["energy_barriers_form"]["generated_sources"][0]["stale_reason"] = reason

    bare = _projection(document, "source-key")
    assert bare is not None
    assert bare.invalid_reason.startswith("This hop is not valid under spin-preserving symmetry.")
    assert bare.row_state == HopRowState(INVALID_HOP_STATUS, stale=True)
    assert INVALID_HOP_STATUS == "not valid"

    job = neb_job(service, document, "source-key", NUDGED_ELASTIC_BAND_CALC_TYPE)
    _bind(definition, "source-key", job.id)
    bound = _projection(document, "source-key")
    assert bound is not None
    assert bound.invalid_reason == bare.invalid_reason


def test_only_sites_the_catalogue_lists_are_matched(default_hop_discovery) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, _source, hop, discovery = default_hop_discovery
    record, _job, _structure, _phonon = seed_relaxed_transition_state(service, document)
    assert transition_state_catalogue_matches(document, hop, discovery).sites

    # A record that no longer stands for its site is not in the catalogue.
    record.stale_reason = "Its relaxation was removed."
    result = transition_state_catalogue_matches(document, hop, discovery)

    assert result.sites == {}
    assert _matched(result) == []


def test_no_energy_is_given_once_the_initial_site_is_relaxed_again(
    default_hop_discovery,
) -> None:
    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches
    from mufinder.services.source_candidates import eligible_energy_barrier_source_candidates

    service = ProjectService()
    document, source, _hop, discovery = default_hop_discovery
    _comparable_endpoints_and_saddle(service, document, source)
    (hop,) = eligible_energy_barrier_source_candidates(document)
    assert transition_state_catalogue_matches(document, hop, discovery).sites

    # The initial site now follows a newer run than the one its hop was made from.
    document.sites[UUID(source["reactant_site_id"])].relaxation_run_id = uuid4()
    (refreshed_hop,) = eligible_energy_barrier_source_candidates(document)
    (readout,) = transition_state_catalogue_matches(
        document, refreshed_hop, discovery
    ).sites.values()

    assert readout.relative_energy_eV is None


@pytest.mark.slow
def test_a_hop_between_images_of_one_site_matches_it_at_both_ends(tmp_path: Path) -> None:

    from mufinder.services.energy_barrier_hops import transition_state_catalogue_matches

    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    same = {
        **source,
        **{
            key.replace("reactant_", "product_"): value
            for key, value in source.items()
            if key.startswith("reactant_")
        },
        "path_end_fractional": [1.25, 0.25, 0.25],
    }
    document.ui_state["energy_barriers_form"]["generated_sources"] = [same]
    definition.parameters["configuration"]["sources"] = [same]
    hop, discovery = _hop_discovery(document)
    start = tuple(float(v) for v in hop.path.start_fractional)
    end = tuple(float(v) for v in hop.path.end_fractional)
    # A candidate a cell away from the final end, but at the same wrapped point.
    beyond = (end[0] - 2.0, end[1], end[2])
    first, second, third, *rest = discovery.candidates
    moved = replace(
        discovery,
        candidates=(
            _moved_to(first, start),
            _moved_to(second, end),
            _moved_to(third, beyond),
            *rest,
        ),
    )

    result = transition_state_catalogue_matches(document, hop, moved)

    def _own(index: int) -> bool:
        (match,) = [
            m for m in result.candidates[index].catalogue_matches if m.key == hop.reactant.key
        ]
        return not match.symmetry_copy

    # Both ends are the site's own position; a periodic copy of an end is not.
    assert _own(0) and _own(1)
    assert not _own(2)
    assert result.sites[hop.reactant.key].endpoint == "both"


def test_a_band_held_only_by_its_definition_keeps_the_invalid_hop_warning(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    reason = (
        "Not listed by Add hops: this hop is not valid under spin-preserving symmetry. "
        "Relax a muon at that position separately and add the hop to it."
    )
    definition.parameters["configuration"]["sources"][0]["stale_reason"] = reason
    job, result = add_band(service, document)
    _bind(definition, "source-key", job.id)
    # The hop is no longer in the page's own list: only its NEB definition holds it.
    document.ui_state["energy_barriers_form"]["generated_sources"] = []

    projection = _projection(document, str(result.id))

    assert projection is not None and projection.is_result_only
    assert projection.invalid_reason.startswith("This hop is not valid under")


def test_a_legacy_add_hops_reason_reads_as_a_stale_endpoint() -> None:
    assert energy_barrier_hop_row_state(
        "ready", endpoint_stale_reason="Not regenerated: the endpoints were relaxed again."
    ) == HopRowState("stale endpoint", stale=True)
