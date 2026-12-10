"""Tests for :mod:`mufinder.services.zpe_ranking`.

That the Quantum Corrections table, the Journal and the survey agree on it is pinned in
``tests/app/workflow_controllers/test_quantum_corrections.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, Job
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.services.source_candidates import (
    PhononZpeSource,
    eligible_quantum_source_candidates,
)
from mufinder.services.zpe_ranking import zpe_ranking
from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE
from tests.support.jobs import set_job_state
from tests.support.muon_sites import add_relaxed_muon_site
from tests.support.quantum_corrections import bind_phonon, store_phonon_result


@pytest.fixture
def document(tmp_path: Path) -> ProjectDocument:
    return ProjectService().create_project(tmp_path / "zpe.mufinder", "ZPE")


def _phonon_job(
    document: ProjectDocument,
    data: dict | None,
    *,
    label: str = "A",
    total_energy: float = -100.0,
) -> tuple[str, Job]:
    """Add one relaxed site with a completed phonon job bound to the active definition."""

    service = ProjectService()
    add_relaxed_muon_site(document, label=label, total_energy=total_energy)
    candidate = next(
        item for item in eligible_quantum_source_candidates(document) if item.site.label == label
    )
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
            parameters={"phonon_job_ids_by_label": {}, "phonon_source_run_ids_by_label": {}},
        )
        document.calculations[definition.id] = definition
    job = bind_phonon(service, document, definition, candidate.key, status=JobStatus.COMPLETED)
    if data is not None:
        store_phonon_result(document, job, data)
    return candidate.key, job


def _ranking(document: ProjectDocument):
    return zpe_ranking(document, eligible_quantum_source_candidates(document))


def test_a_single_site_with_a_current_zpe_is_not_ranked_alone(document) -> None:
    key, _job = _phonon_job(document, {"muon_zpe_total_eV": 0.5})

    ranking = _ranking(document)

    assert ranking.sources[key] is PhononZpeSource.CURRENT
    assert ranking.zpe_eV(key) == 0.5
    assert ranking.corrected_eV(key) is None
    assert (ranking.mark(key), ranking.notes(key), ranking.warned(key)) == ("", (), False)


def test_two_comparable_sites_with_current_zpes_are_ranked_without_a_mark(document) -> None:
    key_a, _job_a = _phonon_job(
        document, {"muon_zpe_total_eV": 0.558}, label="A", total_energy=-100.0
    )
    key_b, _job_b = _phonon_job(
        document, {"muon_zpe_total_eV": 0.654}, label="B", total_energy=-99.743
    )

    ranking = _ranking(document)

    assert ranking.sources[key_a] is PhononZpeSource.CURRENT
    assert ranking.sources[key_b] is PhononZpeSource.CURRENT
    assert ranking.corrected_eV(key_a) == pytest.approx(0.0)
    assert ranking.corrected_eV(key_b) == pytest.approx(0.353)
    assert (ranking.mark(key_a), ranking.notes(key_a), ranking.warned(key_a)) == ("", (), False)
    assert (ranking.mark(key_b), ranking.notes(key_b), ranking.warned(key_b)) == ("", (), False)


def test_a_wrong_mass_warning_marks_the_numbers_but_keeps_its_place(document) -> None:
    key_a, _job_a = _phonon_job(
        document,
        {"muon_zpe_total_eV": 0.5, "phonon_warnings": ["Check the muon mass."]},
        label="A",
        total_energy=-100.0,
    )
    key_b, _job_b = _phonon_job(document, {"muon_zpe_total_eV": 0.6}, label="B", total_energy=-99.9)

    ranking = _ranking(document)

    assert ranking.warned(key_a) is True
    assert key_a not in ranking.flagged
    assert ranking.corrected_eV(key_a) == pytest.approx(0.0)
    assert ranking.corrected_eV(key_b) == pytest.approx(0.2)


def test_a_non_positive_mode_with_no_stored_warning_is_flagged_but_not_marked(document) -> None:
    """The table marks only stored warnings, so nothing else may mark more than it does."""

    key, _job = _phonon_job(
        document, {"muon_zpe_total_eV": 0.5, "muon_zpe_modes": [{"frequency_cm": -300.0}]}
    )

    ranking = _ranking(document)

    assert key in ranking.flagged
    assert ranking.warned(key) is False
    assert ranking.corrected_eV(key) is None
    assert ranking.notes(key) == ()


@pytest.mark.parametrize("status", ["running", JobStatus.DEFINED, "failed"])
def test_a_job_that_is_not_completed_gives_its_site_no_result(document, status) -> None:
    key, job = _phonon_job(document, {"muon_zpe_total_eV": 0.5})
    set_job_state(job, status)

    ranking = _ranking(document)

    assert ranking.results == {}
    assert ranking.zpe_eV(key) is None
    assert ranking.corrected_eV(key) is None
    assert ranking.mark(key) == ""


def test_a_site_with_no_stored_result_has_nothing_to_rank(document) -> None:
    key, _job = _phonon_job(document, None)

    assert _ranking(document).results == {}
    assert _ranking(document).corrected_eV(key) is None


def test_a_project_with_no_definition_ranks_nothing(document) -> None:
    add_relaxed_muon_site(document, label="A")

    ranking = _ranking(document)

    assert ranking.results == {}
    assert ranking.newest_results == {}


def test_reverse_only_run_result_id_link_is_found_by_zpe_ranking(document) -> None:
    from mufinder.domain.models import CalculationRun, Result
    from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE

    key, job = _phonon_job(document, None, label="A", total_energy=-100.0)
    result = Result(
        calculation_run_id=None,
        result_type=QUANTUM_PHONON_CALC_TYPE,
        data={"muon_zpe_total_eV": 0.55},
    )
    run = CalculationRun(job_id=job.id, result_id=result.id, status=JobStatus.COMPLETED)
    document.runs[run.id] = run
    document.results[result.id] = result

    ranking = _ranking(document)

    assert ranking.results == {key: result}
    assert ranking.zpe_eV(key) == pytest.approx(0.55)
    assert ranking.newest_results == {job.id: result}


def test_transition_states_are_excluded_from_equilibrium_zeroing_while_zpe_stays_queryable(
    document,
) -> None:
    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge

    # Give the TS an artificially low total_energy so any bug letting it set the zero is obvious.
    key_eq_a, _ = _phonon_job(
        document, {"muon_zpe_total_eV": 0.90}, label="EqA", total_energy=-100.0
    )
    key_eq_b, _ = _phonon_job(
        document, {"muon_zpe_total_eV": 0.80}, label="EqB", total_energy=-99.6
    )
    key_ts, _ = _phonon_job(
        document,
        {
            "muon_zpe_total_eV": 0.55,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": -350.0, "participation": 0.99},
                {"mode_index": 2, "frequency_cm": 1600.0, "participation": 0.99},
                {"mode_index": 3, "frequency_cm": 1800.0, "participation": 0.99},
            ],
        },
        label="TS1",
        total_energy=-105.0,
    )
    ts_site = next(site for site in document.sites.values() if site.label == "TS1")
    set_site_kind_for_charge(ts_site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)

    ranking = _ranking(document)

    assert ranking.sources[key_ts] is PhononZpeSource.CURRENT
    assert ranking.zpe_eV(key_ts) == pytest.approx(0.55)
    assert ranking.corrected_eV(key_ts) is None
    # Equilibrium zero is EqA (-100.0 + 0.90 = -99.10), not TS1 (-105.0 + 0.55 = -104.45).
    assert ranking.corrected_eV(key_eq_a) == pytest.approx(0.0)
    assert ranking.corrected_eV(key_eq_b) == pytest.approx((-99.6 + 0.80) - (-100.0 + 0.90))


def test_one_equilibrium_site_plus_one_transition_state_does_not_form_an_equilibrium_ranking(
    document,
) -> None:
    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge

    key_eq, _ = _phonon_job(document, {"muon_zpe_total_eV": 0.90}, label="EqA", total_energy=-100.0)
    key_ts, _ = _phonon_job(document, {"muon_zpe_total_eV": 0.55}, label="TS1", total_energy=-99.5)
    ts_site = next(site for site in document.sites.values() if site.label == "TS1")
    set_site_kind_for_charge(ts_site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)

    ranking = _ranking(document)

    assert ranking.zpe_eV(key_eq) == pytest.approx(0.90)
    assert ranking.zpe_eV(key_ts) == pytest.approx(0.55)
    assert ranking.corrected_eV(key_eq) is None
    assert ranking.corrected_eV(key_ts) is None


def test_unrelaxed_transition_state_prescreen_zpe_invalidates_after_geometry_change(
    document,
) -> None:
    from mufinder.domain.models import Structure
    from mufinder.services.source_candidates import (
        PHONON_JOB_MAPPING,
        PHONON_SOURCE_FINGERPRINT_MAPPING,
        eligible_phonon_source_candidates,
    )
    from mufinder.services.stopping_sites import create_transition_state_site

    host = Structure(
        label="Cu",
        lattice_vectors=[[3.6, 0.0, 0.0], [0.0, 3.6, 0.0], [0.0, 0.0, 3.6]],
        species=["Cu", "Cu", "Cu", "Cu"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
    )
    document.structures[host.id] = host
    document.project.host_structure_id = host.id
    ts_record = create_transition_state_site(document, (0.5, 0.25, 0.25), label="ts_bridge")

    candidates = eligible_phonon_source_candidates(
        document, include_unrelaxed_transition_states=True
    )
    ts_cand = next(item for item in candidates if item.key == ts_record.source_key)

    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={
            PHONON_JOB_MAPPING: {},
            PHONON_SOURCE_FINGERPRINT_MAPPING: {ts_cand.key: ts_cand.geometry_fingerprint},
        },
    )
    document.calculations[definition.id] = definition
    job = bind_phonon(
        ProjectService(), document, definition, ts_cand.key, status=JobStatus.COMPLETED
    )
    # Clear source_run_id since unrelaxed pre-screen has no relaxation run.
    definition.parameters.pop("phonon_source_run_ids_by_label", None)
    store_phonon_result(
        document,
        job,
        {
            "muon_zpe_total_eV": 0.56,
            "phonon_scope": "muon_only",
            "source_unrelaxed_transition_state": True,
            "source_geometry_fingerprint": ts_cand.geometry_fingerprint,
        },
    )

    ranking = zpe_ranking(document, candidates)
    assert ranking.sources[ts_cand.key] is PhononZpeSource.CURRENT
    assert ranking.zpe_eV(ts_cand.key) == pytest.approx(0.56)
    assert ranking.corrected_eV(ts_cand.key) is None

    # Moving the unrelaxed TS geometry immediately invalidates the pre-screen ZPE as EARLIER.
    ts_site = document.sites[ts_record.representative_site_id]
    ts_site.initial_fractional_position = [0.5, 0.30, 0.25]
    updated_candidates = eligible_phonon_source_candidates(
        document, include_unrelaxed_transition_states=True
    )
    updated_ranking = zpe_ranking(document, updated_candidates)
    assert updated_ranking.sources[ts_cand.key] is PhononZpeSource.EARLIER
    assert updated_ranking.mark(ts_cand.key) == "earlier"

    # Rewriting the mutable definition fingerprint map to match the new geometry
    # must NEVER mask a conflicting immutable result.data provenance fingerprint.
    new_ts_cand = next(item for item in updated_candidates if item.key == ts_record.source_key)
    definition.parameters[PHONON_SOURCE_FINGERPRINT_MAPPING][ts_cand.key] = (
        new_ts_cand.geometry_fingerprint
    )
    tampered_ranking = zpe_ranking(document, updated_candidates)
    assert tampered_ranking.sources[ts_cand.key] is PhononZpeSource.EARLIER
    assert tampered_ranking.mark(ts_cand.key) == "earlier"
